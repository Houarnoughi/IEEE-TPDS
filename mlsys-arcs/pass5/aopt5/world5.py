"""ARCS-OPT pass 5 benchmark (CALIBRATED REPLAY), built on the pass-4 environment (imported read-only).
Additions: (1) server validation set V with clean provenance: by default V is ALWAYS development-pool positions 4800-4999 (training-file images never
given to clients), also in held-out runs, where pass 4 used test-file positions; options: pass-4 behaviour ('pool'), partly mislabeled V, class-shifted V;
(2) defects that need not raise local loss: 'remap' (every label of a defective client mapped through one fixed derangement of the classes) and
'dup' (a defective client trains on a handful of distinct images repeated); (3) prior-work baselines on the server side: FLTrust trust scores and
aggregation (Cao et al., NDSS 2021) with V as the root dataset, and a ClipFL-style scheme (Morafah et al., 2024): validation-ranked aggregation,
noise-candidacy counts, one pruning step; (4) an optional second workload, FEMNIST digits with writers as clients (use_femnist)."""
from __future__ import annotations
import json, math, os, sys, hashlib
import numpy as np, torch
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser("~/mlsys-arcs/pass4/aopt4")); import world4 as W4
W3 = W4.W3; W2 = W4.W2; W1 = W2.W1; codec = W4.codec; PROF = W4.PROF; forward = W4.forward; STEPS = W4.STEPS; feasible = W4.feasible; check = W4.check; features = W4.features; FEAT_NAMES = W4.FEAT_NAMES; FSETS = W4.FSETS
DEFAULT5 = dict(val_source="train", val_mislabel=0.0, val_shift=False, trust=False, agg="fedavg", clip_T1=10, clip_p=0.33, dup_k=16)
def cost_table(): return json.load(open(f"{HERE}/out/cost_table2.json"))
_FEM = {}
def use_femnist():
    """Process-wide switch to the FEMNIST-digits workload: replaces the data loader and the partition function of the imported pass-1 module in memory."""
    Z = np.load(f"{HERE}/data/femnist_digits.npz"); mu, sd = float(Z["mu"]), float(Z["sd"]); wtr = Z["wtr"]; by = [np.flatnonzero(wtr == w) for w in range(int(wtr.max()) + 1)]
    def data(device):
        if device not in _FEM:
            f = lambda a: torch.from_numpy((a.astype(np.float32) / 255.0 - mu) / sd).to(device); _FEM[device] = dict(Xtr=f(Z["xtr"]), ytr=torch.from_numpy(Z["ytr"]).to(device), Xdev=f(Z["xdev"]), ydev=torch.from_numpy(Z["ydev"]).to(device), Xtest=f(Z["xtest"]), ytest=torch.from_numpy(Z["ytest"]).to(device), ytr_np=Z["ytr"])
        return _FEM[device]
    def partition(cfg, seed, ytr): rng = np.random.default_rng(350000 + seed); return [by[w] for w in rng.permutation(len(by))[: cfg["n_clients"]]]          # one writer per client, new writers for every seed
    W1.data = data; W1.partition = partition; _FEM["on"] = True


class Env(W4.Env):
    def __init__(self, cfg, seed, trace_id, split="dev", device="cuda:0", table=None):
        c = dict(DEFAULT5); c.update(cfg or {}); new = c.get("defect") in ("remap", "dup"); kind = c.get("defect"); self._V = None; self.ts = None
        if new: c["defect"] = "none"
        super().__init__(c, seed, trace_id, split, device, table or cost_table()); c = self.cfg; N = self.N; c["defect"] = kind
        if new:
            rng = np.random.default_rng(320000 + seed); self.bad[rng.permutation(N)[: int(round(c["bad_frac"] * N))]] = True; g = torch.Generator().manual_seed(330000 + seed)
            for i in np.flatnonzero(self.bad):
                if kind == "remap":
                    while True:
                        perm = torch.randperm(10, generator=g)
                        if bool((perm != torch.arange(10)).all()): break
                    self.ylocal[i] = perm.to(device)[self.ylocal[i]]
                else: sel = torch.randint(len(self.parts[i]), (c["dup_k"],), generator=g).to(device); pos = sel[torch.randint(c["dup_k"], (len(self.parts[i]),), generator=g).to(device)]; self.parts[i] = self.parts[i][pos]; self.ylocal[i] = self.ylocal[i][pos]
        self.ts = np.full(N, np.nan); self.ncs = np.zeros(N); self.nseen = np.zeros(N); self.pruned = np.zeros(N, bool)

    def _eval_xy(self, half):
        c = self.cfg
        if half != "V" or c.get("val_source", "train") == "pool": return super()._eval_xy(half)
        if self._V is None:
            X, y = self.D["Xdev"], self.D["ydev"]; v = c.get("val_n", 200)
            if c.get("val_shift"): idx = (3000 + torch.nonzero(y[3000:5000] < 5)[:, 0])[-v:]; Xv, yv = X[idx], y[idx].clone()                      # class-shifted V: only classes 0-4
            else: Xv, yv = X[5000 - v:5000], y[5000 - v:5000].clone()
            if c.get("val_mislabel", 0) > 0: g = torch.Generator().manual_seed(77); m = (torch.rand(len(yv), generator=g) < c["val_mislabel"]).to(yv.device); yv[m] = (yv[m] + torch.randint(1, 10, (int(m.sum()),), generator=g).to(yv.device)) % 10
            self._V = (Xv, yv)
        return self._V

    def _server_update(self):
        """FLTrust root-dataset update: the server runs the clients' local procedure (same steps, batch, learning rate) on V from the current model."""
        c = self.cfg; X, y = self._eval_xy("V"); st = STEPS[self.model]; g = torch.Generator().manual_seed(int(hashlib.sha256(f"srv|{self.seed}|{self.t}".encode()).hexdigest()[:12], 16)); pos = torch.randint(len(y), (st, c["batch"]), generator=g).to(self.dev)
        P = {k: v[None].clone().requires_grad_(True) for k, v in self.P.items()}
        for s in range(st):
            l = torch.nn.functional.cross_entropy(forward(self.model, P, X[pos[s]][None])[0], y[pos[s]]); gr = torch.autograd.grad(l, list(P.values()))
            with torch.no_grad():
                for p, g_ in zip(P.values(), gr): p -= c["lr"] * g_
        return torch.cat([(P[k].detach()[0] - self.P[k]).reshape(-1) for k in self.P])

    def apply(self, clients, q):
        c = self.cfg; S = len(clients); P0 = {k: v.clone() for k, v in self.P.items()}; flat0 = torch.cat([q[k].reshape(S, -1) for k in q], 1); ts = None; keep = None
        if c["trust"] or c["agg"] == "fltrust":
            g0 = self._server_update(); ts = torch.relu((flat0 @ g0) / (flat0.norm(dim=1) * g0.norm() + 1e-12))
            for j, i in enumerate(clients): self.ts[i] = float(ts[j]) if np.isnan(self.ts[i]) else 0.5 * self.ts[i] + 0.5 * float(ts[j])
        if c["agg"] == "clipfl" and self.t < c["clip_T1"]:                                   # phase I: rank the received client models on V; the top half is aggregated, the rest collect a noise-candidacy count
            X, y = self._eval_xy("V"); PS = {k: self.P[k][None] + q[k] for k in self.P}
            with torch.no_grad(): acc = (forward(self.model, PS, X[None].expand(S, -1, -1)).argmax(2) == y[None]).float().mean(1).cpu().numpy()
            m = max(1, int(math.ceil(S / 2))); order = np.argsort(-acc, kind="stable"); keep = sorted(order[:m].tolist())
            for j, i in enumerate(clients): self.nseen[i] += 1; self.ncs[i] += 0 if j in keep else 1
        flat = super().apply(clients, q)
        if c["agg"] == "fltrust":
            tot = float(ts.sum()); scale = ts * g0.norm() / (flat0.norm(dim=1) + 1e-12)
            self.P = {k: P0[k] + ((scale.view(-1, *([1] * (q[k].dim() - 1))) * q[k]).sum(0) / tot if tot > 1e-9 else 0.0) for k in P0}
        elif keep is not None:
            w = torch.tensor(self.n[[clients[j] for j in keep]], device=self.dev, dtype=torch.float32); w = w / w.sum(); self.P = {k: P0[k] + (w.view(-1, *([1] * (q[k].dim() - 1))) * q[k][keep]).sum(0) for k in P0}
        if c["agg"] == "clipfl" and self.t == c["clip_T1"] - 1:                               # single pruning step: the share clip_p of all clients with the highest candidacy rate (among clients seen) is excluded for good
            rate = np.where(self.nseen > 0, self.ncs / np.maximum(self.nseen, 1), -1.0); k = int(round(c["clip_p"] * self.N)); cand = [i for i in np.argsort(-rate, kind="stable") if rate[i] > 0][:k]; self.pruned[cand] = True
        if c["agg"] != "fedavg" and c["val_n"]: self.vl = self._val_class_loss({k: v[None] for k, v in self.P.items()})[0]
        return flat

    def observe(self):
        o = super().observe(); o["ts"] = self.ts.copy(); o["pruned"] = self.pruned.copy(); return o
    def summary(self):
        s = super().summary(); s["pruned"] = int(self.pruned.sum()); s["pruned_bad"] = int((self.pruned & self.bad).sum()); return s


def run_episode(controller, cfg, seed, trace_id, split="dev", device="cuda:0"):
    import time
    env = Env(cfg, seed, trace_id, split, device); controller.reset(env.observe()); lat = []; nrep = 0
    while not env.done:
        obs = env.observe(); t0 = time.perf_counter(); prop = controller.act(obs); lat.append(time.perf_counter() - t0); act, rep = check(obs, prop); nrep += len(rep); env.repairs = nrep; env.step(act)
    s = env.summary(); s.update(decision_ms_mean=1e3 * float(np.mean(lat)), repairs=nrep, seed=seed, trace_id=trace_id, split=split, controller=controller.name); return s


def run_oracle(cfg, seed, trace_id, split="dev", device="cuda:0", mode="value", record=None, profile="INT4"):
    """Counterfactual reference and fitting-episode recorder; same construction as pass 4 (see world4.run_oracle), on the pass-5 environment."""
    env = Env(cfg, seed, trace_id, split, device); c = env.cfg; fb = env.tab["frame_bytes"][profile]; rng = np.random.default_rng(999 + seed)
    while not env.done:
        obs = env.observe(); cand = [i for i in range(env.N) if feasible(obs, i) and env.completion(i, profile) <= c["deadline_s"]]; kmax = int(min(c["K"], obs["round_budget"] // fb)); sel = []; pre = None
        if cand and kmax > 0:
            upd, losses = env._train(cand); q = env.quantized(upd, [profile] * len(cand)); pre = (cand, upd, losses)
            def loss_of(idx):
                w = torch.tensor(env.n[[cand[j] for j in idx]] / env.n[[cand[j] for j in idx]].sum(), device=env.dev, dtype=torch.float32); P = {k: env.P[k] + (w.view(-1, *([1] * (q[k].dim() - 1))) * q[k][idx]).sum(0) for k in env.P}; return env.evaluate(P, "A", True)
            if record is not None:
                allj = list(range(len(cand))); full = loss_of(allj)
                for j, i in enumerate(cand): record.append(dict(seed=seed, round=env.t, client=int(i), loo_gain=(loss_of([x for x in allj if x != j]) - full) if len(cand) > 1 else 0.0, n_cand=len(cand), feat=features(obs, i), bad=bool(env.bad[i]), train_loss=float(losses[j])))
            if mode == "value":
                chosen = []; path = []
                while len(chosen) < min(kmax, len(cand)):
                    best = None
                    for j in range(len(cand)):
                        if j in chosen: continue
                        l = loss_of(chosen + [j])
                        if best is None or l < best[0]: best = (l, j)
                    chosen.append(best[1]); path.append(best[0])
                lo = min(3, len(chosen)); size = lo + int(np.argmin(path[lo - 1:])) if chosen else 0; sel = [(cand[j], profile) for j in chosen[:size]]
            else: sel = [(int(x), profile) for x in rng.permutation(cand)[:kmax]]
        act, rep = check(obs, sel); env.step(act, pretrained=pre if act else None)
    s = env.summary(); s.update(seed=seed, trace_id=trace_id, split=split, controller=f"oracle_{mode}"); return s
