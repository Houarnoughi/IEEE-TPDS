"""ARCS-OPT pass 3 benchmark (CALIBRATED REPLAY), built on the pass-2 environment (imported read-only).
Additions: data regimes in which WHO participates matters (pathological label skew, label-noise clients); server-side history signals that a
deployable scheduler can use (reported loss, update norm, agreement of a client's update with the rest of the round); evaluation split in two
halves (A: only for the counterfactual oracle's selection; B: the half on which every controller, and the oracle, is scored); an optional
one-client-per-device constraint used to mirror the physical testbed."""
from __future__ import annotations
import json, math, os, sys, hashlib
import numpy as np, torch
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser("~/mlsys-arcs/pass2/aopt2")); import world2 as W2          # read-only reuse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import codec
PROF = codec.PROFILES; TIERS = W2.TIERS; forward = W2.forward; STEPS = W2.STEPS
DEFAULT3 = dict(data_regime="dir03", bad_frac=1 / 3, label_noise=0.8, one_per_device=False, device_of=None, eval_half=5000)


def cost_table(): return json.load(open(f"{HERE}/out/cost_table2.json"))


def shard_partition(seed, ytr, n_clients, shards_per_client=2):
    """Pathological label skew: sort by label, cut into n_clients * shards_per_client shards, give each client `shards_per_client` shards."""
    rng = np.random.default_rng(310000 + seed); order = np.argsort(ytr[:40000], kind="stable"); sh = np.array_split(order, n_clients * shards_per_client); p = rng.permutation(len(sh))
    return [np.concatenate([sh[p[i * shards_per_client + j]] for j in range(shards_per_client)]) for i in range(n_clients)]


class Env(W2.Env):
    def __init__(self, cfg, seed, trace_id, split="dev", device="cuda:0", table=None):
        c3 = dict(DEFAULT3); c3.update(cfg or {}); super().__init__({k: v for k, v in c3.items()}, seed, trace_id, split, device, table or cost_table()); c = self.cfg; N = self.N
        if c["data_regime"] in ("skew", "skew_quality"):
            self.parts = [torch.from_numpy(p).to(device) for p in shard_partition(seed, self.D["ytr_np"], N)]; self.n = np.array([len(p) for p in self.parts], float)
        self.ylocal = [self.D["ytr"][p].clone() for p in self.parts]; self.bad = np.zeros(N, bool)          # per-client label arrays (shards may overlap, so noise must not leak)
        if c["data_regime"] in ("quality", "skew_quality"):
            rng = np.random.default_rng(320000 + seed); self.bad[rng.permutation(N)[: int(round(c["bad_frac"] * N))]] = True; g = torch.Generator().manual_seed(330000 + seed)
            for i in np.flatnonzero(self.bad):
                m = (torch.rand(len(self.parts[i]), generator=g) < c["label_noise"]).to(device); self.ylocal[i][m] = torch.randint(0, 10, (int(m.sum()),), generator=g).to(device)
        if c["device_of"] is not None: self.tiers = [c["device_tiers"][d] for d in c["device_of"]]
        self.agree = np.full(N, np.nan); self.unorm = np.full(N, np.nan); self.curve = [(0.0, 0.0, self.evaluate())]

    # ---- evaluation: half B for scoring, half A for the oracle only
    def _eval_xy(self, half):
        X, y = (self.D["Xdev"], self.D["ydev"]) if self.split == "dev" else (self.D["Xtest"], self.D["ytest"]); h = self.cfg.get("eval_half", 5000); return (X[:h], y[:h]) if half == "A" else (X[h:2 * h], y[h:2 * h])
    def evaluate(self, P=None, half="B", loss=False):
        X, y = self._eval_xy(half); P = self.P if P is None else P
        with torch.no_grad():
            lg = forward(self.model, {k: v[None] for k, v in P.items()}, X[None])[0]; return float(torch.nn.functional.cross_entropy(lg, y)) if loss else float((lg.argmax(1) == y).float().mean())

    def _train(self, clients):
        c = self.cfg; S = len(clients); P = {k: v[None].repeat(S, *([1] * v.dim())).clone().requires_grad_(True) for k, v in self.P.items()}; losses = torch.zeros(S, device=self.dev); idx = []; ys = []; st = STEPS[self.model]
        for i in clients:
            g = torch.Generator().manual_seed(int(hashlib.sha256(f"{self.seed}|{self.t}|{i}".encode()).hexdigest()[:12], 16)); pos = torch.randint(len(self.parts[i]), (st, c["batch"]), generator=g).to(self.dev); idx.append(self.parts[i][pos]); ys.append(self.ylocal[i][pos])
        idx = torch.stack(idx); ys = torch.stack(ys)
        for s in range(st):
            x = self.D["Xtr"][idx[:, s]]; y = ys[:, s]; l = torch.nn.functional.cross_entropy(forward(self.model, P, x).reshape(-1, 10), y.reshape(-1), reduction="none").reshape(S, -1).mean(1); gr = torch.autograd.grad(l.sum(), list(P.values()))
            with torch.no_grad():
                for p, g_ in zip(P.values(), gr): p -= c["lr"] * g_
                losses += l.detach()
        return {k: (v.detach() - self.P[k][None]) for k, v in P.items()}, (losses / st).cpu().numpy()

    def quantized(self, upd, profiles):
        """Decoded updates as the server receives them: dict name -> (S, ...)."""
        return {k: torch.stack([codec.roundtrip(upd[k][j], p) for j, p in enumerate(profiles)]) for k in upd}

    def apply(self, clients, q):
        """FedAvg aggregation of decoded updates over the given clients; also updates the server-side history signals. Returns flat vectors."""
        w = torch.tensor(self.n[clients] / self.n[clients].sum(), device=self.dev, dtype=torch.float32); flat = torch.cat([q[k].reshape(len(clients), -1) for k in q], 1); agg = (w[:, None] * flat).sum(0)
        for k in self.P: self.P[k] = self.P[k] + (w.view(-1, *([1] * (q[k].dim() - 1))) * q[k]).sum(0)
        norms = flat.norm(dim=1); med = float(norms.median())
        for j, i in enumerate(clients):
            self.unorm[i] = float(norms[j]) / max(med, 1e-12)
            if len(clients) > 1:
                rest = agg - w[j] * flat[j]; a = float(torch.dot(flat[j], rest) / (flat[j].norm() * rest.norm() + 1e-12)); self.agree[i] = a if np.isnan(self.agree[i]) else 0.5 * self.agree[i] + 0.5 * a
        return flat

    def observe(self):
        o = super().observe(); o["agree"] = self.agree.copy(); o["unorm"] = self.unorm.copy(); o["device_of"] = self.cfg["device_of"]; o["one_per_device"] = self.cfg["one_per_device"]; return o

    def step(self, action, pretrained=None):
        """As pass 2, plus history signals. `pretrained` = (clients, updates, losses) lets the counterfactual oracle reuse updates it already computed."""
        c = self.cfg; t = self.t; assert not self.done; succ, fail, tmax, rb = [], [], 0.0, 0.0; duty = c["regime"] == "duty"
        for i, p in action:
            T = self.completion(i, p); fb = self.tab["frame_bytes"][p]
            if duty: self.cool[i] = c["cooldown"] + 1
            if T <= c["deadline_s"]: succ.append((i, p)); rb += fb; tmax = max(tmax, T)
            else:
                tx = self.tab["tiers"][self.tiers[i]]["link_ratio"] * 8.0 * fb / (self.tr["bw"][t, i] * 1e6); tx0 = T - tx; rb += fb * max(0.0, min(1.0, (c["deadline_s"] - tx0) / max(tx, 1e-9))); tmax = c["deadline_s"]; fail.append((i, p)); self.n_fail[i] += 1
        if succ:
            cl = [i for i, _ in succ]
            if pretrained is None: upd, losses = self._train(cl)
            else:
                pc, pu, pl = pretrained; sel = [pc.index(i) for i in cl]; upd = {k: v[sel] for k, v in pu.items()}; losses = pl[sel]
            self.apply(cl, self.quantized(upd, [p for _, p in succ]))
            for j, i in enumerate(cl): self.last_loss[i] = losses[j]; self.last_part[i] = t; self.n_part[i] += 1
        dt = (tmax + self.tab["server_accept_s"] * len(succ)) if action else c["idle_tick_s"]; self.elapsed += dt; self.bytes += rb; self.t += 1; self.cool = np.maximum(self.cool - 1, 0)
        if action: self.dts.append(dt)
        acc = self.evaluate() if succ else self.curve[-1][2]; self.curve.append((self.elapsed, self.bytes, acc))
        rec = dict(round=t, selected=[(int(i), p) for i, p in action], success=[(int(i), p) for i, p in succ], failed=[(int(i), p) for i, p in fail], dt=dt, bytes=rb, acc=acc, no_contributor=not succ)
        self.log.append(rec); self.done = self.elapsed >= c["time_budget_s"] or (c["byte_cap"] - self.bytes) < self.tab["frame_bytes"]["INT4"] or self.t >= c["max_rounds"]; return rec

    def summary(self):
        s = super().summary(); s["bad_share_of_successes"] = float(sum(self.n_part[self.bad]) / max(1, self.n_part.sum())); s["bad_clients"] = int(self.bad.sum()); return s


def feasible(obs, i): return W2.feasible(obs, i)


def check(obs, action):
    """Common feasibility checker of pass 2 plus the optional one-client-per-device constraint."""
    act, rep = W2.check(obs, action)
    if obs.get("one_per_device"):
        used = set(); out = []
        for i, p in act:
            d = obs["device_of"][i]
            if d in used: rep.append(("device_busy", i, p)); continue
            used.add(d); out.append((i, p))
        act = out
    return act, rep


def run_episode(controller, cfg, seed, trace_id, split="dev", device="cuda:0", keep_log=False):
    import time
    env = Env(cfg, seed, trace_id, split, device); controller.reset(env.observe()); lat = []; nrep = 0
    while not env.done:
        obs = env.observe(); t0 = time.perf_counter(); prop = controller.act(obs); lat.append(time.perf_counter() - t0); act, rep = check(obs, prop); nrep += len(rep); env.repairs = nrep; env.step(act)
    s = env.summary(); s.update(decision_ms_mean=1e3 * float(np.mean(lat)), decision_ms_max=1e3 * float(np.max(lat)), repairs=nrep, seed=seed, trace_id=trace_id, split=split, controller=getattr(controller, "name", type(controller).__name__), solver=getattr(controller, "stats", lambda: {})())
    if keep_log: s["log"] = env.log; s["curve"] = env.curve
    return s


def run_oracle(cfg, seed, trace_id, split="dev", device="cuda:0", mode="value", record=None, profile="INT4"):
    """COUNTERFACTUAL UPPER BOUND, not a deployable controller. Each round it (1) knows which clients would really meet the deadline with `profile`,
    (2) trains every such client, and (3) mode 'value': builds a forward-selection path (each step adds the client whose inclusion gives the lowest cross-entropy of the aggregated model on
    evaluation half A) up to K and the round byte budget, and keeps the best prefix of at least 3 clients. It is a ONE-ROUND hindsight selector: an upper
    reference for participant choice at matched resources, not a bound over whole trajectories; mode 'random': picks uniformly among the same
    truly-feasible clients (same count limit). Scored on half B like every controller. Only the selected clients' bytes and time are charged.
    `record`: list receiving per-candidate features and realised solo marginal values (for fitting the value model on development episodes)."""
    env = Env(cfg, seed, trace_id, split, device); c = env.cfg; fb = env.tab["frame_bytes"][profile]; rng = np.random.default_rng(999 + seed)
    while not env.done:
        obs = env.observe(); cand = [i for i in range(env.N) if feasible(obs, i) and env.completion(i, profile) <= c["deadline_s"]]; kmax = int(min(c["K"], obs["round_budget"] // fb)); sel = []; pre = None
        if cand and kmax > 0:
            upd, losses = env._train(cand); q = env.quantized(upd, [profile] * len(cand)); pre = (cand, upd, losses); base = env.evaluate(half="A", loss=True)
            def loss_of(idx):
                w = torch.tensor(env.n[[cand[j] for j in idx]] / env.n[[cand[j] for j in idx]].sum(), device=env.dev, dtype=torch.float32); P = {k: env.P[k] + (w.view(-1, *([1] * (q[k].dim() - 1))) * q[k][idx]).sum(0) for k in env.P}; return env.evaluate(P, "A", True)
            if record is not None:
                allj = list(range(len(cand))); full = loss_of(allj)             # leave-one-out value inside the round's candidate set: loss without the client minus loss with it
                for j, i in enumerate(cand): record.append(dict(seed=seed, round=env.t, client=int(i), solo_gain=base - loss_of([j]), loo_gain=(loss_of([x for x in allj if x != j]) - full) if len(cand) > 1 else 0.0, n_cand=len(cand), base_loss=base, feat=features(obs, i), bad=bool(env.bad[i])))
            if mode == "value":
                chosen = []; path = []                       # forward selection path up to kmax clients
                while len(chosen) < min(kmax, len(cand)):
                    best = None
                    for j in range(len(cand)):
                        if j in chosen: continue
                        l = loss_of(chosen + [j])
                        if best is None or l < best[0]: best = (l, j)
                    chosen.append(best[1]); path.append(best[0])
                lo = min(3, len(chosen)); size = lo + int(np.argmin(path[lo - 1:])) if chosen else 0        # best prefix with at least 3 clients (a pure loss-greedy stop starves training)
                sel = [cand[j] for j in chosen[:size]]
            else: sel = [int(x) for x in rng.permutation(cand)[:kmax]]
        act, rep = check(obs, [(i, profile) for i in sel]); env.step(act, pretrained=pre if act else None)
    s = env.summary(); s.update(seed=seed, trace_id=trace_id, split=split, controller=f"oracle_{mode}"); return s


FEAT_NAMES = ("last_loss", "sqrt_n", "age", "seen", "agree", "unorm", "n_part", "acc", "loss_x_agree")
def features(obs, i):
    seen = 0.0 if np.isnan(obs["agree"][i]) else 1.0; ag = 0.0 if not seen else float(obs["agree"][i]); un = 1.0 if np.isnan(obs["unorm"][i]) else float(obs["unorm"][i]); ll = float(obs["last_loss"][i]) / math.log(10.0)
    return [ll, float(np.sqrt(obs["n"][i] / obs["n"].mean())), float(obs["age"][i]) / 10.0, seen, ag, un, float(min(obs["n_part"][i], 10)) / 10.0, float(obs["acc"]), ll * ag]
