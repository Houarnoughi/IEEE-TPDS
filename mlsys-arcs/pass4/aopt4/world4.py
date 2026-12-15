"""ARCS-OPT pass 4 benchmark (CALIBRATED REPLAY), built on the pass-3 environment (imported read-only).
Additions: (1) subtler client defects: uniform label noise at any rate, class-dependent label flips, additive feature corruption, each with a Dirichlet or a
label-shard partition; (2) server-side history signals meant to separate 'unusual data' from 'bad data': a label distribution inferred from each
decoded update's output-bias term, class-conditional agreement of output-layer rows, class need, and (assumption stated in the manifest) scores on a
small server-held validation set V; (3) a recorder of all candidate features for fitting value models on development episodes.
Evaluation split: B = pool[5000:10000] scores every arm (identical to pass 3); A = pool[0:4800] is used only by the counterfactual oracle and for
value-model targets; V = pool[4800:5000] is the server validation set (200 labelled images, disjoint from A and B)."""
from __future__ import annotations
import json, math, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser("~/mlsys-arcs/pass3/aopt3")); import world3 as W3, codec          # read-only reuse
W2 = W3.W2; PROF = W3.PROF; forward = W3.forward; STEPS = W3.STEPS; feasible = W3.feasible; check = W3.check
DEFAULT4 = dict(partition="dir03", defect="none", defect_rate=0.0, bad_frac=1 / 3, feat_sigma=2.0, feat_mode="noise", feat_mask=0.7, val_n=200, hist_beta=0.5)
FLIP = [6, 3, 4, 1, 2, 7, 0, 5, 6, 7]          # class-dependent confusions (T-shirt<->shirt, trouser<->dress, pullover<->coat, sandal<->sneaker, bag->shirt, boot->sneaker)
def cost_table(): return json.load(open(f"{HERE}/out/cost_table2.json"))


class Env(W3.Env):
    def __init__(self, cfg, seed, trace_id, split="dev", device="cuda:0", table=None):
        c = dict(DEFAULT4); c.update(cfg or {}); sk = c["partition"] == "skew"; uni = c["defect"] == "uniform"
        c["data_regime"] = ("skew_quality" if sk else "quality") if uni else ("skew" if sk else "dir03"); c["label_noise"] = c["defect_rate"] if uni else 0.0      # uniform noise: exactly the pass-3 generator
        super().__init__(c, seed, trace_id, split, device, table or cost_table()); c = self.cfg; N = self.N
        if c["defect"] in ("classdep", "feat"):
            rng = np.random.default_rng(320000 + seed); self.bad[rng.permutation(N)[: int(round(c["bad_frac"] * N))]] = True; g = torch.Generator().manual_seed(330000 + seed)
            if c["defect"] == "classdep":
                T = torch.tensor(FLIP, device=device)
                for i in np.flatnonzero(self.bad): m = (torch.rand(len(self.parts[i]), generator=g) < c["defect_rate"]).to(device); self.ylocal[i][m] = T[self.ylocal[i][m]]
            else:                                   # corrupted copies of the bad clients' images are appended to a private copy of the training tensor
                X = [self.D["Xtr"]]; off = len(self.D["Xtr"])
                for i in np.flatnonzero(self.bad):
                    x0 = self.D["Xtr"][self.parts[i]]
                    if c["feat_mode"] == "noise": x1 = x0 + c["feat_sigma"] * torch.randn(len(x0), 784, generator=g).to(device)                  # additive Gaussian noise (first design; can make local training diverge)
                    elif c["feat_mode"] == "perm": x1 = x0[:, torch.randperm(784, generator=g).to(device)]                                     # one fixed pixel permutation per defective client (bounded values)
                    else: x1 = torch.where((torch.rand(len(x0), 784, generator=g) < c["feat_mask"]).to(device), x0.min(), x0)                    # 'mask': that share of each image's pixels set to background
                    X.append(x1); self.parts[i] = torch.arange(off, off + len(self.parts[i]), device=device); off += len(self.parts[i])
                self.D = dict(self.D, Xtr=torch.cat(X))
        self.pi = np.full((N, 10), np.nan); self.cc = np.full(N, np.nan); self.vloo = np.full(N, np.nan); self.vsolo = np.full(N, np.nan); self.vown = np.full(N, np.nan); self.R = None; self.cmass = np.full(10, 0.1); self.vl = self._val_class_loss({k: v[None] for k, v in self.P.items()})[0]

    def _eval_xy(self, half):
        X, y = (self.D["Xdev"], self.D["ydev"]) if self.split == "dev" else (self.D["Xtest"], self.D["ytest"]); v = self.cfg.get("val_n", 200)
        return (X[:5000 - v], y[:5000 - v]) if half == "A" else (X[5000 - v:5000], y[5000 - v:5000]) if half == "V" else (X[5000:10000], y[5000:10000])
    def _val_class_loss(self, PS):
        """Per-class mean cross-entropy on V for S stacked models: (S, 10) numpy (classes absent from V get the overall mean)."""
        X, y = self._eval_xy("V"); S = next(iter(PS.values())).shape[0]
        with torch.no_grad():
            l = torch.nn.functional.cross_entropy(forward(self.model, PS, X[None].expand(S, -1, -1)).reshape(-1, 10), y.repeat(S), reduction="none").reshape(S, -1); oh = torch.nn.functional.one_hot(y, 10).float(); cnt = oh.sum(0)
            pc = (l @ oh) / cnt.clamp_min(1); pc = torch.where(cnt[None] > 0, pc, l.mean(1, keepdim=True)); return np.concatenate([pc.cpu().numpy(), l.mean(1, keepdim=True).cpu().numpy()], 1)[:, :11]

    def apply(self, clients, q):
        """Server-side scoring of the decoded updates (before aggregation), then the pass-3 aggregation and history update."""
        c = self.cfg; S = len(clients); be = c["hist_beta"]; w = torch.tensor(self.n[clients] / self.n[clients].sum(), device=self.dev, dtype=torch.float32)
        z = (q["f2b"] / (c["lr"] * STEPS[self.model])).clamp_min(0); ssum = z.sum(1, keepdim=True); ph = torch.where(ssum > 1e-9, z / ssum.clamp_min(1e-9), torch.full_like(z, 0.1))          # inferred label distribution (S, 10)
        rows = q["f2w"]; cont = ph[:, :, None] * rows; tot = cont.sum(0); R0 = self.R if self.R is not None else torch.zeros_like(tot)                    # class-conditional agreement of output rows
        for j, i in enumerate(clients):
            ref = R0 + (tot - cont[j]); nr = ref.norm(dim=1); nj = rows[j].norm(dim=1); ok = (nr > 1e-12) & (nj > 1e-12)
            if bool(ok.any()):
                cos = (rows[j] * ref).sum(1) / (nr * nj + 1e-12); wt = ph[j] * ok; a = float((wt * cos).sum() / wt.sum().clamp_min(1e-9)) if float(wt.sum()) > 1e-9 else float(cos[ok].mean()); self.cc[i] = a if np.isnan(self.cc[i]) else be * self.cc[i] + (1 - be) * a
        mass = ph.sum(0); self.R = torch.where(mass[:, None] > 1e-9, be * R0 + (1 - be) * tot / mass.clamp_min(1e-9)[:, None], R0)
        if c["val_n"]:                                                                                   # validation-set scores: solo application and leave-one-out inside the round
            def stack(ws): return {k: self.P[k][None] + torch.einsum("ms,s...->m...", ws, q[k]) for k in self.P}
            eye = torch.eye(S, device=self.dev); wl = w[None].repeat(S, 1) * (1 - eye); wl = wl / wl.sum(1, keepdim=True).clamp_min(1e-9); L = self._val_class_loss(stack(torch.cat([eye, wl, w[None]]))); base = self.vl; phn = ph.cpu().numpy()
            for j, i in enumerate(clients):
                solo = (base[10] - L[j, 10]) / max(base[10], 1e-6); own = float((phn[j] * (base[:10] - L[j, :10])).sum()) / max(base[10], 1e-6); loo = ((L[S + j, 10] - L[2 * S, 10]) / max(base[10], 1e-6)) if S > 1 else 0.0
                for arr, v in ((self.vsolo, solo), (self.vown, own), (self.vloo, loo)): arr[i] = v if np.isnan(arr[i]) else be * arr[i] + (1 - be) * v
        phn = ph.cpu().numpy()
        for j, i in enumerate(clients): self.pi[i] = phn[j] if np.isnan(self.pi[i, 0]) else be * self.pi[i] + (1 - be) * phn[j]
        self.cmass = 0.8 * self.cmass + 0.2 * (w.cpu().numpy()[:, None] * phn).sum(0); flat = super().apply(clients, q)
        if c["val_n"]: self.vl = self._val_class_loss({k: v[None] for k, v in self.P.items()})[0]
        return flat

    def observe(self):
        o = super().observe(); o.update(pi=self.pi.copy(), cc=self.cc.copy(), vloo=self.vloo.copy(), vsolo=self.vsolo.copy(), vown=self.vown.copy(), vl=self.vl.copy(), cmass=self.cmass.copy()); return o


FEAT_NAMES = W3.FEAT_NAMES + ("cc_agree", "pi_entropy", "class_need", "val_loo", "val_solo", "val_own", "val_need")
FSETS = {"l9r": list(range(9)), "lc": list(range(12)), "val": list(range(9)) + [12, 13], "lcval": list(range(16))}
def features(obs, i):
    """All 16 server-side features of client i at decision time (value models use subsets, see FSETS)."""
    f = W3.features(obs, i); seen = not np.isnan(obs["pi"][i, 0]); pi = obs["pi"][i] if seen else np.full(10, 0.1); nz = lambda a: 0.0 if np.isnan(a[i]) else float(a[i])
    ent = float(-(pi * np.log(pi + 1e-9)).sum() / math.log(10.0)); need = float((pi / (10.0 * obs["cmass"] + 0.2)).sum() / (1.0 / 1.2)); vl = obs["vl"]; vneed = float((pi * vl[:10]).sum() / max(vl[:10].mean(), 1e-6))
    return f + [nz(obs["cc"]), ent, need, nz(obs["vloo"]), nz(obs["vsolo"]), nz(obs["vown"]), vneed]


def run_episode(controller, cfg, seed, trace_id, split="dev", device="cuda:0"):
    import time
    env = Env(cfg, seed, trace_id, split, device); controller.reset(env.observe()); lat = []; nrep = 0
    while not env.done:
        obs = env.observe(); t0 = time.perf_counter(); prop = controller.act(obs); lat.append(time.perf_counter() - t0); act, rep = check(obs, prop); nrep += len(rep); env.repairs = nrep; env.step(act)
    s = env.summary(); s.update(decision_ms_mean=1e3 * float(np.mean(lat)), repairs=nrep, seed=seed, trace_id=trace_id, split=split, controller=controller.name); return s


def run_oracle(cfg, seed, trace_id, split="dev", device="cuda:0", mode="value", record=None, profile="INT4", policy=None):
    """COUNTERFACTUAL reference, not a deployable controller (same construction as pass 3, with A = 4,800 images). Each round it trains every client
    that would really meet the deadline; mode 'value' keeps the best prefix (>= 3 clients) of a forward-selection path on the realised loss on A;
    mode 'random' picks uniformly among the same clients; mode 'policy' lets `policy` (a controller) choose and only records.
    `record` receives, for every truly feasible candidate, its 16 features and its leave-one-out loss reduction on A inside the candidate set."""
    env = Env(cfg, seed, trace_id, split, device); c = env.cfg; fb = env.tab["frame_bytes"][profile]; rng = np.random.default_rng(999 + seed)
    if policy is not None: policy.reset(env.observe())
    while not env.done:
        obs = env.observe(); cand = [i for i in range(env.N) if feasible(obs, i) and env.completion(i, profile) <= c["deadline_s"]]; kmax = int(min(c["K"], obs["round_budget"] // fb)); sel = []; pre = None
        if cand and kmax > 0:
            upd, losses = env._train(cand); q = env.quantized(upd, [profile] * len(cand)); pre = (cand, upd, losses)
            def loss_of(idx):
                w = torch.tensor(env.n[[cand[j] for j in idx]] / env.n[[cand[j] for j in idx]].sum(), device=env.dev, dtype=torch.float32); P = {k: env.P[k] + (w.view(-1, *([1] * (q[k].dim() - 1))) * q[k][idx]).sum(0) for k in env.P}; return env.evaluate(P, "A", True)
            if record is not None:
                allj = list(range(len(cand))); full = loss_of(allj)
                for j, i in enumerate(cand): record.append(dict(seed=seed, round=env.t, client=int(i), loo_gain=(loss_of([x for x in allj if x != j]) - full) if len(cand) > 1 else 0.0, n_cand=len(cand), feat=features(obs, i), bad=bool(env.bad[i])))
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
            elif mode == "random": sel = [(int(x), profile) for x in rng.permutation(cand)[:kmax]]
        if mode == "policy": sel = policy.act(obs)
        act, rep = check(obs, sel); ok = pre is not None and all((i in pre[0]) for i, p in act if env.completion(i, p) <= c["deadline_s"]); env.step(act, pretrained=pre if (act and ok) else None)
    s = env.summary(); s.update(seed=seed, trace_id=trace_id, split=split, controller=f"oracle_{mode}"); return s
