"""ARCS-OPT pass 2: common benchmark (CALIBRATED REPLAY). Changes from pass 1:
  * two workloads: 'mlp' (upload-dominated reference) and 'cnn' (local compute is a large share of completion on the Pis);
  * completion replayed from the pass-2 measured table, whose link term was fitted on SHAPED-link physical runs;
  * a budget-aware per-round byte budget (pacing of the episode byte cap) that is part of the common constraints for every controller;
  * a frozen deadline safety margin used by every measured-estimate controller;
  * regime 'duty': known duty-cycle availability calendars plus a per-client cooldown after each attempt (cross-round coupling).
Wire profiles FP32 / INT8 / INT4 are transport encodings of an FP32-trained update. Nothing here is a physical FL run."""
from __future__ import annotations
import json, math, os, sys, hashlib
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codec
sys.path.insert(0, os.path.expanduser("~/mlsys-arcs/pass1"))
from aopt import world as W1                                   # read-only reuse: data loading, partitioning, trace generator

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROF = codec.PROFILES; TIERS = W1.TIERS
SHAPES = {"mlp": {"w1": (256, 784), "b1": (256,), "w2": (128, 256), "b2": (128,), "w3": (10, 128), "b3": (10,)},
          "cnn": {"c1w": (16, 1, 3, 3), "c1b": (16,), "c2w": (32, 16, 3, 3), "c2b": (32,), "f1w": (64, 1568), "f1b": (64,), "f2w": (10, 64), "f2b": (10,)}}
STEPS = {"mlp": 50, "cnn": 30}

DEFAULT = dict(model="cnn", n_clients=24, tier_counts=dict(ws_gpu=2, ws_cpu=2, pi5=6, pi4=8, pi3=6), K=6, deadline_s=3.0, round_bytes=1.5e6, time_budget_s=90.0, byte_cap=12.0e6, max_rounds=60, idle_tick_s=1.0,
               batch=32, lr=0.05, dirichlet=0.3, bw_median=dict(ws_gpu=20.0, ws_cpu=20.0, pi5=3.0, pi4=2.0, pi3=1.2), bw_rho=0.8, bw_sigma=0.6, load_rho=0.8, load_sigma=0.35, p_on_on=0.92, p_off_off=0.6,
               compute_noise=0.05, telemetry_noise=0.10, eval_n=10000, pacing=True, regime="ordinary", cooldown=4, duty_periods=(8, 10, 12), duty_on=(2, 5), duty_dropout=0.05, target_acc=0.75)


def cost_table(path=None): return json.load(open(path or f"{HERE}/out/cost_table2.json"))


def forward(model, P, x):
    """Batched over S client replicas. x: (S, B, 784)."""
    if model == "mlp":
        h = torch.relu(torch.baddbmm(P["b1"][:, None, :], x, P["w1"].transpose(1, 2))); h = torch.relu(torch.baddbmm(P["b2"][:, None, :], h, P["w2"].transpose(1, 2))); return torch.baddbmm(P["b3"][:, None, :], h, P["w3"].transpose(1, 2))
    S, B = x.shape[0], x.shape[1]; F = torch.nn.functional; z = x.reshape(S, B, 28, 28).transpose(0, 1)                      # (B, S, 28, 28): clients as channel groups
    z = F.max_pool2d(torch.relu(F.conv2d(z, P["c1w"].reshape(S * 16, 1, 3, 3), P["c1b"].reshape(-1), padding=1, groups=S)), 2)
    z = F.max_pool2d(torch.relu(F.conv2d(z, P["c2w"].reshape(S * 32, 16, 3, 3), P["c2b"].reshape(-1), padding=1, groups=S)), 2)
    z = z.reshape(B, S, 1568).transpose(0, 1); h = torch.relu(torch.baddbmm(P["f1b"][:, None, :], z, P["f1w"].transpose(1, 2))); return torch.baddbmm(P["f2b"][:, None, :], h, P["f2w"].transpose(1, 2))


def init_model(model, seed, device):
    g = torch.Generator().manual_seed(1000 + seed); P = {}
    for k, s in SHAPES[model].items():
        fan = int(np.prod(s[1:])) if len(s) > 1 else 1; P[k] = (torch.randn(s, generator=g) * math.sqrt(2.0 / fan) if len(s) > 1 else torch.zeros(s)).to(device)
    return P


def calendar(cfg, trace_id, tiers):
    """Known duty-cycle calendar (regime 'duty'): client i is scheduled on in round t iff (t + phase_i) mod period_i < on_i. Workstation tiers are always on.
    Unscheduled dropouts (probability duty_dropout per scheduled round) are NOT in the calendar that controllers see."""
    rng = np.random.default_rng(880000 + trace_id); N, T = cfg["n_clients"], cfg["max_rounds"] + 16; per = rng.choice(cfg["duty_periods"], N); on = rng.integers(cfg["duty_on"][0], cfg["duty_on"][1] + 1, N); ph = rng.integers(0, 12, N)
    cal = np.array([[((t + ph[i]) % per[i]) < on[i] or tiers[i].startswith("ws") for i in range(N)] for t in range(T)]); drop = rng.random((T, N)) < cfg["duty_dropout"]; return cal, cal & ~drop


class Env:
    def __init__(self, cfg, seed, trace_id, split="dev", device="cuda:0", table=None):
        self.cfg = dict(DEFAULT); self.cfg.update(cfg or {}); c = self.cfg; self.seed, self.trace_id, self.split, self.dev, self.model = seed, trace_id, split, device, c["model"]
        self.tab = (table or cost_table())[self.model]; self.D = W1.data(device); c1 = dict(W1.DEFAULT); c1.update({k: c[k] for k in ("n_clients", "tier_counts", "max_rounds", "bw_median", "bw_rho", "bw_sigma", "load_rho", "load_sigma", "p_on_on", "p_off_off", "compute_noise", "telemetry_noise", "dirichlet")})
        c1["max_rounds"] = c["max_rounds"] + 14; self.tr = W1.gen_traces(c1, trace_id); self.N = c["n_clients"]; self.tiers = self.tr["tiers"]
        if c["regime"] == "duty": self.cal, self.tr["avail"] = calendar(c, trace_id, self.tiers)
        self.parts = [torch.from_numpy(p).to(device) for p in W1.partition(c1, seed, self.D["ytr_np"])]; self.n = np.array([len(p) for p in self.parts], float)
        self.P = init_model(self.model, seed, device); self.t = 0; self.elapsed = 0.0; self.bytes = 0.0; self.cool = np.zeros(self.N, int); self.last_loss = np.full(self.N, math.log(10.0)); self.last_part = np.full(self.N, -1, int)
        self.n_part = np.zeros(self.N, int); self.n_fail = np.zeros(self.N, int); self.log = []; self.curve = [(0.0, 0.0, self.evaluate())]; self.done = False; self.repairs = 0; self.dts = []

    def evaluate(self):
        X, y = (self.D["Xdev"], self.D["ydev"]) if self.split == "dev" else (self.D["Xtest"], self.D["ytest"]); n = self.cfg["eval_n"]
        with torch.no_grad(): return float((forward(self.model, {k: v[None] for k, v in self.P.items()}, X[None, :n])[0].argmax(1) == y[:n]).float().mean())

    def _train(self, clients):
        c = self.cfg; S = len(clients); P = {k: v[None].repeat(S, *([1] * v.dim())).clone().requires_grad_(True) for k, v in self.P.items()}; losses = torch.zeros(S, device=self.dev); idx = []; st = STEPS[self.model]
        for i in clients:
            g = torch.Generator().manual_seed(int(hashlib.sha256(f"{self.seed}|{self.t}|{i}".encode()).hexdigest()[:12], 16)); idx.append(self.parts[i][torch.randint(len(self.parts[i]), (st, c["batch"]), generator=g).to(self.dev)])
        idx = torch.stack(idx)
        for s in range(st):
            x = self.D["Xtr"][idx[:, s]]; y = self.D["ytr"][idx[:, s]]; l = torch.nn.functional.cross_entropy(forward(self.model, P, x).reshape(-1, 10), y.reshape(-1), reduction="none").reshape(S, -1).mean(1); gr = torch.autograd.grad(l.sum(), list(P.values()))
            with torch.no_grad():
                for p, g_ in zip(P.values(), gr): p -= c["lr"] * g_
                losses += l.detach()
        return {k: (v.detach() - self.P[k][None]) for k, v in P.items()}, (losses / st).cpu().numpy()

    def completion(self, i, p, t=None):
        t = self.t if t is None else t; T = self.tab["tiers"][self.tiers[i]]; fb = self.tab["frame_bytes"][p]
        return T["train_s"] * self.tr["load"][t, i] * self.tr["cnoise"][t, i] + T["encode_s"][p] + T["fixed_s"] + T["link_ratio"] * 8.0 * fb / (self.tr["bw"][t, i] * 1e6)

    def round_budget(self):
        """Budget-aware common constraint: the episode byte cap is paced over the rounds expected to remain in the time budget
        (expected round time = mean of the realised round times so far, initially the deadline). Capped by the per-round limit."""
        c = self.cfg; left = c["byte_cap"] - self.bytes
        if not c["pacing"]: return float(min(c["round_bytes"], left))
        er = float(np.mean(self.dts)) if self.dts else c["deadline_s"]; rounds_left = max(1.0, min((c["time_budget_s"] - self.elapsed) / er, c["max_rounds"] - self.t)); return float(max(0.0, min(c["round_bytes"], left, left / rounds_left)))

    def observe(self):
        c = self.cfg; t = self.t; tp = max(t - 1, 0); duty = c["regime"] == "duty"; N = self.N
        if duty:                                       # scheduled calendar only (no realised dropouts): rounds left in the current window, rounds until the next scheduled window
            left = np.array([next((h for h in range(13) if not self.cal[t + h, i]), 13) for i in range(N)]); nxt = np.array([next((h for h in range(13) if self.cal[t + h, i]), 13) for i in range(N)]); cal = self.cal[t:t + 12].copy()
        else: left = np.full(N, 13); nxt = np.zeros(N, int); cal = None
        return dict(round=t, N=N, tiers=list(self.tiers), avail=self.tr["avail"][t].copy(), cool=(self.cool.copy() if duty else np.zeros(N, int)), tokens=np.where((self.cool > 0) & duty, 0, 1), window_left=left, next_window=nxt, calendar=cal,
                    bw_obs=self.tr["bw"][tp] * self.tr["tnoise"][tp], load_obs=self.tr["load"][tp].copy(), n=self.n.copy(), last_loss=self.last_loss.copy(), age=np.where(self.last_part < 0, 10, np.minimum(t - self.last_part, 10)), n_part=self.n_part.copy(),
                    acc=self.curve[-1][2], time_left=c["time_budget_s"] - self.elapsed, bytes_left=c["byte_cap"] - self.bytes, round_budget=self.round_budget(), cfg=c, table=self.tab, logbw_mu=self.tr["logbw_mu"], model=self.model)

    def step(self, action):
        c = self.cfg; t = self.t; assert not self.done; succ, fail, tmax, rb = [], [], 0.0, 0.0; duty = c["regime"] == "duty"
        for i, p in action:
            T = self.completion(i, p); fb = self.tab["frame_bytes"][p]
            if duty: self.cool[i] = c["cooldown"] + 1                      # decremented at the end of this round, so the client is infeasible for the next `cooldown` rounds
            if T <= c["deadline_s"]: succ.append((i, p)); rb += fb; tmax = max(tmax, T)
            else:
                tx = self.tab["tiers"][self.tiers[i]]["link_ratio"] * 8.0 * fb / (self.tr["bw"][t, i] * 1e6); tx0 = T - tx; rb += fb * max(0.0, min(1.0, (c["deadline_s"] - tx0) / max(tx, 1e-9))); tmax = c["deadline_s"]; fail.append((i, p)); self.n_fail[i] += 1
        if succ:
            cl = [i for i, _ in succ]; upd, losses = self._train(cl); w = torch.tensor(self.n[cl] / self.n[cl].sum(), device=self.dev, dtype=torch.float32)
            for k in self.P:
                q = torch.stack([codec.roundtrip(upd[k][j], p) for j, (_, p) in enumerate(succ)]); self.P[k] = self.P[k] + (w.view(-1, *([1] * (q.dim() - 1))) * q).sum(0)
            for j, i in enumerate(cl): self.last_loss[i] = losses[j]; self.last_part[i] = t; self.n_part[i] += 1
        dt = (tmax + self.tab["server_accept_s"] * len(succ)) if action else c["idle_tick_s"]; self.elapsed += dt; self.bytes += rb; self.t += 1; self.cool = np.maximum(self.cool - 1, 0)
        if action: self.dts.append(dt)
        acc = self.evaluate() if succ else self.curve[-1][2]; self.curve.append((self.elapsed, self.bytes, acc))
        rec = dict(round=t, selected=[(int(i), p) for i, p in action], success=[(int(i), p) for i, p in succ], failed=[(int(i), p) for i, p in fail], dt=dt, bytes=rb, acc=acc, no_contributor=not succ)
        self.log.append(rec); self.done = self.elapsed >= c["time_budget_s"] or (c["byte_cap"] - self.bytes) < self.tab["frame_bytes"]["INT4"] or self.t >= c["max_rounds"]; return rec

    def summary(self):
        c = self.cfg; TB = c["time_budget_s"]; area = 0.0; pt, pa = 0.0, self.curve[0][2]; final = pa; t_target = b_target = None
        for (tt, bb, aa) in self.curve[1:]:
            if tt > TB or bb > c["byte_cap"] * 1.0000001: break
            area += pa * (tt - pt); pt, pa = tt, aa; final = aa
            if t_target is None and aa >= c["target_acc"]: t_target, b_target = tt, bb
        area += pa * max(0.0, TB - pt)
        return dict(auc=area / TB, final_acc=final, bytes=min(self.bytes, c["byte_cap"]), elapsed=self.elapsed, rounds=self.t, t_target=t_target, b_target=b_target, successes=int(self.n_part.sum()), failures=int(self.n_fail.sum()),
                    no_contributor_rounds=sum(r["no_contributor"] for r in self.log), distinct_clients=int((self.n_part > 0).sum()), jain=float(self.n_part.sum() ** 2 / (self.N * (self.n_part ** 2).sum() + 1e-9)),
                    part_by_tier={t: int(sum(self.n_part[i] for i in range(self.N) if self.tiers[i] == t)) for t in TIERS}, profile_counts={p: sum(1 for r in self.log for _, q in r["success"] if q == p) for p in PROF}, repairs=self.repairs)


def feasible(obs, i):
    return bool(obs["avail"][i]) and obs["cool"][i] == 0


def check(obs, action):
    """Common feasibility checker. Hard constraints: valid, one profile per client, client available and not cooling down, at most K clients,
    and the budget-aware per-round byte budget (obs['round_budget']). Returns (repaired ordered action, list of repairs)."""
    c = obs["cfg"]; fb = obs["table"]["frame_bytes"]; out = []; rep = []; used = set(); b = 0.0
    for i, p in action:
        i = int(i)
        if p not in PROF or not (0 <= i < obs["N"]): rep.append(("invalid", i, p)); continue
        if i in used: rep.append(("duplicate", i, p)); continue
        if not obs["avail"][i]: rep.append(("unavailable", i, p)); continue
        if obs["cool"][i] > 0: rep.append(("cooldown", i, p)); continue
        if len(out) >= c["K"]: rep.append(("over_K", i, p)); continue
        if b + fb[p] > obs["round_budget"] + 1e-6: rep.append(("over_bytes", i, p)); continue
        out.append((i, p)); used.add(i); b += fb[p]
    return out, rep


def run_episode(controller, cfg, seed, trace_id, split="dev", device="cuda:0", table=None, keep_log=False):
    import time
    env = Env(cfg, seed, trace_id, split, device, table); controller.reset(env.observe()); lat = []; nrep = 0
    while not env.done:
        obs = env.observe(); t0 = time.perf_counter(); prop = controller.act(obs); lat.append(time.perf_counter() - t0); act, rep = check(obs, prop); nrep += len(rep); env.repairs = nrep; env.step(act)
    s = env.summary(); s.update(decision_ms_mean=1e3 * float(np.mean(lat)), decision_ms_max=1e3 * float(np.max(lat)), repairs=nrep, seed=seed, trace_id=trace_id, split=split, controller=getattr(controller, "name", type(controller).__name__), solver=getattr(controller, "stats", lambda: {})())
    if keep_log: s["log"] = env.log; s["curve"] = env.curve
    return s
