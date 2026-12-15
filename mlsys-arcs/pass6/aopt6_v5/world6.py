"""ARCS-OPT pass 6 benchmark (CALIBRATED REPLAY), built on the pass-5 environment (imported read-only; passes 1-5 are not modified).
Additions:
  * per-round systems log: predicted completion time of every selected client, bytes sent and bytes wasted on late uploads, decision time;
  * client-reported loss statistics (mean and root-mean-square of the per-sample loss) and observed durations, for Oort and for a privacy-compatible signal;
  * scale: any number of clients; optional 'trace' bandwidth mode that replays real 4G/LTE throughput logs (Ghent dataset, 40 logs, 1 s samples),
    one log and offset per client, rescaled to a per-client median (tier median x lognormal factor); optional heterogeneous availability;
  * a second, larger workload: CIFAR-10 with a CIFAR-style ResNet-18 (GroupNorm), 11.17 M parameters (use_cifar);
  * oracle with a sampled candidate pool and a smaller selection set, for the large settings."""
from __future__ import annotations
import json, math, os, sys, glob, pickle, io, hashlib
import numpy as np, torch
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser("~/mlsys-arcs/pass5/aopt5")); import world5 as W5
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import nets6
W4 = W5.W4; W3 = W5.W3; W2 = W5.W2; W1 = W5.W1; codec = W5.codec; PROF = W5.PROF; feasible = W5.feasible; check = W5.check; features = W5.features; STEPS = W2.STEPS
DEFAULT6 = dict(bw_mode="ar1", bw_hetero_sigma=0.5, avail_hetero=False, oracle_pool=0, oracle_n=0, score_charge_s=0.0, human_labels=None, human_scope="all", load_scale=1.0, load_midround=False, late_policy="drop", stale_weight=0.5, busy_carry=False, speed_skew=0.0)
def cost_table(): return json.load(open(f"{HERE}/out/cost_table6.json")) if os.path.exists(f"{HERE}/out/cost_table6.json") else json.load(open(f"{HERE}/out/cost_table2.json"))
use_femnist = W5.use_femnist
_C = {}; _TR = {}


class _SafeUnpickler(pickle.Unpickler):
    """The CIFAR batches are pickles; only the numpy array constructors they need are allowed."""
    OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy._core.multiarray", "_reconstruct")}
    def find_class(self, module, name):
        if (module, name) in self.OK: return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")
def _cifar_raw():
    d = os.path.expanduser("~/research/arcs-opt/data/cifar-10-batches-py"); X = []; Y = []
    for f in [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]:
        b = _SafeUnpickler(open(f"{d}/{f}", "rb"), encoding="bytes").load(); X.append(np.asarray(b[b"data"], np.uint8)); Y.append(np.asarray(b[b"labels"], np.int64))
    return np.concatenate(X[:5]), np.concatenate(Y[:5]), X[5], Y[5]
def cifar_arrays():
    """uint8 arrays and the split: 40,000 client images, 10,000 development-pool images (both from the training file), official test file for held-out."""
    if "raw" not in _C:
        X, y, Xt, yt = _cifar_raw(); p = np.random.default_rng(12345).permutation(50000); tr, va = p[:40000], p[40000:]; f = X[tr].astype(np.float32) / 255; _C["raw"] = dict(xtr=X[tr], ytr=y[tr], xdev=X[va], ydev=y[va], xtest=Xt, ytest=yt, mu=float(f.mean()), sd=float(f.std()))
    return _C["raw"]
def use_cifar():
    """Process-wide switch to the CIFAR-10 / ResNet-18 workload: replaces, in memory only, the data loader, the model initialiser and the forward function of the imported modules."""
    def data(device):
        if device not in _C:
            Z = cifar_arrays(); f = lambda a: torch.from_numpy((a.astype(np.float32) / 255.0 - Z["mu"]) / Z["sd"]).to(device); _C[device] = dict(Xtr=f(Z["xtr"]), ytr=torch.from_numpy(Z["ytr"]).to(device), Xdev=f(Z["xdev"]), ydev=torch.from_numpy(Z["ydev"]).to(device), Xtest=f(Z["xtest"]), ytest=torch.from_numpy(Z["ytest"]).to(device), ytr_np=Z["ytr"])
        return _C[device]
    old_fwd, old_init = W2.forward, W2.init_model
    fwd = lambda model, P, x: nets6.forward(model, P, x) if model in nets6.ARCH else old_fwd(model, P, x); ini = lambda model, seed, device: nets6.init(model, seed, device) if model in nets6.ARCH else old_init(model, seed, device)
    W1.data = data; W2.init_model = ini
    for m in (W2, W3, W4, W5): m.forward = fwd
    for k in nets6.ARCH: STEPS.setdefault(k, 5 if k == "resnet18p" else 10)
    _C["on"] = True


def _traces():
    if not _TR:
        for f in sorted(glob.glob(f"{HERE}/external/traces/ghent4g/report_*.log")):
            a = np.loadtxt(f, usecols=(4, 5)); mbps = 8.0 * a[:, 0] / np.maximum(a[:, 1], 1.0) / 1e3            # bytes per interval (ms) -> Mbit/s
            if len(mbps) >= 200: _TR[os.path.basename(f)] = mbps
    return _TR


class Env(W5.Env):
    def __init__(self, cfg, seed, trace_id, split="dev", device="cuda:0", table=None):
        c = dict(DEFAULT6); c.update(cfg or {}); super().__init__(c, seed, trace_id, split, device, table or cost_table()); c = self.cfg; N = self.N; T = self.tr["bw"].shape[0]; rng = np.random.default_rng(660000 + trace_id)
        if c["bw_mode"] == "trace":                # real 4G/LTE throughput dynamics, one log and offset per client, 4 s windows, rescaled to the client's median
            logs = list(_traces().values()); fac = np.exp(rng.normal(0, c["bw_hetero_sigma"], N))
            for i in range(N):
                x = logs[rng.integers(len(logs))]; w = 4; n = len(x) // w; r = x[: n * w].reshape(n, w).mean(1); o = rng.integers(n); r = np.maximum(np.take(r, np.arange(o, o + T), mode="wrap"), 1e-3)
                med = c["bw_median"][self.tiers[i]] * fac[i]; self.tr["bw"][:, i] = np.clip(r / np.median(r) * med, 0.05, 200.0); self.tr["logbw_mu"][i] = math.log(med)
        if c["avail_hetero"] and c["regime"] != "duty":   # per-client on/off persistence: some clients are almost always on, some rarely
            pon = rng.beta(8, 1.2, N); poff = rng.beta(3, 2, N); av = np.zeros((T, N), bool); av[0] = rng.random(N) < 0.8
            for t in range(1, T): av[t] = np.where(av[t - 1], rng.random(N) < pon, rng.random(N) > poff)
            self.tr["avail"] = av
        self.last_rms = np.full(N, math.log(10.0)); self.last_dur = np.full(N, np.nan); self._rms = {}; self.syslog = []
        if c["load_scale"] != 1.0: self.tr["load"] = 1.0 + c["load_scale"] * (self.tr["load"] - 1.0)          # POST HOC dose-response: the pass-1 background-load process scaled around 1 (0 = no load)
        self.slow_classes = []
        if c["speed_skew"] > 0:                    # POST HOC speed-data correlation: two classes are held mostly by the slowest tier (RPi 3B+): that share of the
            # other clients' samples of these classes is moved to the RPi 3B+ clients (round robin); labels stay clean
            rs = np.random.default_rng(880000 + seed); self.slow_classes = sorted(int(x) for x in rs.choice(10, 2, replace=False)); slow = [i for i in range(N) if self.tiers[i] == "pi3"]; ytr = self.D["ytr"]; give = []
            for i in range(N):
                if i in slow: continue
                y_i = ytr[self.parts[i]]; m = ((y_i == self.slow_classes[0]) | (y_i == self.slow_classes[1])) & (torch.from_numpy(rs.random(len(y_i)) < c["speed_skew"]).to(device)); give.append(self.parts[i][m]); self.parts[i] = self.parts[i][~m]
            give = torch.cat(give) if give else None
            if give is not None and len(slow):
                for k, i in enumerate(slow): self.parts[i] = torch.cat([self.parts[i], give[k::len(slow)]])
            self.ylocal = [ytr[p_].clone() for p_ in self.parts]; self.n = np.array([len(p_) for p_ in self.parts], float)
        if c["human_labels"]:                      # POST HOC (2026-11-25): real annotation noise, CIFAR-10N (Wei et al., ICLR 2022; CC BY-NC 4.0). The clients' LOCAL labels are
            # replaced by the human labels of the same images ("aggre": majority of three annotators, 9.0% wrong; "worse": worst annotator, 40.2% wrong).
            # human_scope "all": every client; "third": one third of the clients (the others keep clean labels). Test and server-side labels stay clean.
            L = np.load(f"{HERE}/external/cifar10n/cifar10n_labels.npz"); tr = np.random.default_rng(12345).permutation(50000)[:40000]; Z = cifar_arrays(); assert (L["clean_label"][tr] == Z["ytr"]).all()
            hl = torch.from_numpy(L[c["human_labels"] + "_label"][tr]).to(device); who = range(N)
            if c["human_scope"] == "third": self.bad[np.random.default_rng(320000 + seed).permutation(N)[: int(round(N / 3))]] = True; who = np.flatnonzero(self.bad)
            self.human_noise = np.zeros(N)
            for i in who: y0 = self.ylocal[i]; self.ylocal[i] = hl[self.parts[i]].to(y0.dtype); self.human_noise[i] = float((self.ylocal[i] != y0).float().mean())
        if c["score_charge_s"] > 0:                # server scoring time charged INSIDE the round deadline: uploads must arrive score_charge_s earlier (schedulers see the
            c["deadline_s"] = c["deadline_s"] - c["score_charge_s"]      # shortened deadline) and every round with at least one upload lasts score_charge_s longer

    def _eval_xy(self, half):
        n = self.cfg.get("oracle_n", 0)
        if half == "A" and n: X, y = super()._eval_xy("A"); return X[:n], y[:n]
        return super()._eval_xy(half)

    def _train(self, clients):
        """As passes 3-5, and additionally the root-mean-square of the per-sample loss (the statistic Oort asks clients to report)."""
        c = self.cfg; S = len(clients); P = {k: v[None].repeat(S, *([1] * v.dim())).clone().requires_grad_(True) for k, v in self.P.items()}; losses = torch.zeros(S, device=self.dev); sq = torch.zeros(S, device=self.dev); idx = []; ys = []; st = STEPS[self.model]
        for i in clients:
            g = torch.Generator().manual_seed(int(hashlib.sha256(f"{self.seed}|{self.t}|{i}".encode()).hexdigest()[:12], 16)); pos = torch.randint(len(self.parts[i]), (st, c["batch"]), generator=g).to(self.dev); idx.append(self.parts[i][pos]); ys.append(self.ylocal[i][pos])
        idx = torch.stack(idx); ys = torch.stack(ys)
        cut = getattr(self, "_cut", None) or {}; nst = torch.tensor([cut.get(int(i), st) for i in clients], device=self.dev)          # partial work: client i stops after nst[i] local steps
        for s in range(st):
            x = self.D["Xtr"][idx[:, s]]; y = ys[:, s]; lps = torch.nn.functional.cross_entropy(W3.forward(self.model, P, x).reshape(-1, 10), y.reshape(-1), reduction="none").reshape(S, -1); l = lps.mean(1); gr = torch.autograd.grad(l.sum(), list(P.values())); on = (s < nst).float()
            with torch.no_grad():
                for p, g_ in zip(P.values(), gr): p -= c["lr"] * g_ * on.view(-1, *([1] * (g_.dim() - 1)))
                losses += l.detach(); sq += (lps.detach() ** 2).mean(1)
        rms = torch.sqrt(sq / st).cpu().numpy()
        for j, i in enumerate(clients): self._rms[int(i)] = float(rms[j])
        return {k: (v.detach() - self.P[k][None]) for k, v in P.items()}, (losses / st).cpu().numpy()

    def step(self, action, pretrained=None, decision_ms=None):
        c = self.cfg; t = self.t; fb = self.tab["frame_bytes"]; D = c["deadline_s"]; pol = c["late_policy"]; st = STEPS[self.model]; self._cut = {}; nstale = 0
        if pol == "stale1" and getattr(self, "_pending", None):          # POST HOC stale admission: last round's late updates join now, FedAvg among themselves, weight stale_weight (staleness 1)
            pc, pq, pl = self._pending; self._pending = None; self.apply(pc, {k: c["stale_weight"] * v for k, v in pq.items()}); nstale = len(pc)
            for j, i in enumerate(pc): self.last_loss[i] = pl[j]; self.last_part[i] = t - 1; self.n_part[i] += 1
        if pol == "partial":                                              # POST HOC partial work (FedProx-style, no proximal term): a client that would be late stops training early and uploads on time
            for i, p in action:
                T0 = float(self.completion(i, p))
                if T0 > D:
                    Tt = self.tab["tiers"][self.tiers[i]]; tr = Tt["train_s"] * self.tr["load"][t, i] * self.tr["cnoise"][t, i]; k = int(math.floor(st * (0.98 * D - (T0 - tr)) / max(tr, 1e-9)))
                    if k >= 1: self._cut[int(i)] = min(k, st)
        comp = {int(i): float(self.completion(i, p)) for i, p in action}
        if pol == "stale1":
            late = [(i, p) for i, p in action if D < comp[int(i)] <= 2.0 * D]
            if late:
                lc = [i for i, _ in late]; upd, ll = self._train(lc); self._pending = (lc, self.quantized(upd, [p for _, p in late]), ll)
                for i, _ in late:
                    if t + 1 < self.tr["avail"].shape[0]: self.tr["avail"][t + 1, i] = False          # the device is still busy in the next round
        rec = super().step(action, pretrained); rec["stale_admitted"] = nstale; rec["partial"] = dict(self._cut)
        if c["busy_carry"]:                                             # POST HOC: a late job keeps its device busy after the deadline, as on the boards (the frozen replay frees the client at the deadline)
            av = self.tr["avail"]; dof = c.get("device_of") if c.get("one_per_device") else None
            for i, p in rec["failed"]:
                n = max(1, int(math.ceil((comp[int(i)] - D) / D))); who = [j for j in range(self.N) if dof[j] == dof[i]] if dof else [i]
                for j in who: av[t + 1: t + 1 + n, j] = False
        if pol == "stale1" and getattr(self, "_pending", None): self.bytes += sum(fb[p] for i, p in action if D < comp[int(i)] <= 2.0 * D) - (rec["bytes"] - sum(fb[p] for i, p in rec["success"]))          # the late frames are delivered in full
        if c["score_charge_s"] > 0 and action:
            self.elapsed += c["score_charge_s"]; rec["dt"] += c["score_charge_s"]; self.dts[-1] += c["score_charge_s"]; e, b_, a_ = self.curve[-1]; self.curve[-1] = (self.elapsed, b_, a_); self.done = self.done or self.elapsed >= c["time_budget_s"]
        sent = sum(fb[p] for i, p in rec["success"]); wasted = rec["bytes"] - sent
        for i, p in rec["success"]: self.last_rms[i] = self._rms.get(int(i), self.last_rms[i]); self.last_dur[i] = comp[int(i)]
        for i, p in rec["failed"]: self.last_dur[i] = c["deadline_s"] * 1.5                       # the server only knows that a late client took longer than the deadline
        self.syslog.append(dict(round=t, dt=rec["dt"], n_sel=len(action), n_ok=len(rec["success"]), n_late=len(rec["failed"]), completions=comp, bytes_ok=sent, bytes_wasted=wasted, acc=rec["acc"], elapsed=self.elapsed, decision_ms=decision_ms)); return rec

    def completion(self, i, p, t=None):
        cut = getattr(self, "_cut", None)
        if cut and int(i) in cut:          # partial work: training stops after cut[i] of the local steps
            t_ = self.t if t is None else t; T = self.tab["tiers"][self.tiers[i]]; fb = self.tab["frame_bytes"][p]
            return T["train_s"] * self.tr["load"][t_, i] * self.tr["cnoise"][t_, i] * cut[int(i)] / STEPS[self.model] + T["encode_s"][p] + T["fixed_s"] + T["link_ratio"] * 8.0 * fb / (self.tr["bw"][t_, i] * 1e6)
        if not self.cfg["load_midround"]: return super().completion(i, p, t)
        t = self.t if t is None else t; T = self.tab["tiers"][self.tiers[i]]; fb = self.tab["frame_bytes"][p]; L = self.tr["load"]; t2 = min(t + 1, L.shape[0] - 1)          # POST HOC: half of the job under this round's load, half under the next round's
        return T["train_s"] * 0.5 * (L[t, i] + L[t2, i]) * self.tr["cnoise"][t, i] + T["encode_s"][p] + T["fixed_s"] + T["link_ratio"] * 8.0 * fb / (self.tr["bw"][t, i] * 1e6)
    def observe(self):
        o = super().observe(); o["last_rms"] = self.last_rms.copy(); o["last_dur"] = self.last_dur.copy(); return o


def sysmetrics(env, target=None):
    """Systems metrics of one finished episode, from its per-round log."""
    L = [r for r in env.syslog if r["n_sel"] > 0]; c = env.cfg; comp = [v for r in L for v in r["completions"].values()]; dts = [r["dt"] for r in L]; att = sum(r["n_sel"] for r in L); late = sum(r["n_late"] for r in L); ok = sum(r["bytes_ok"] for r in L); wa = sum(r["bytes_wasted"] for r in L)
    dm = [r["decision_ms"] for r in L if r["decision_ms"] is not None]; ttt = None
    if target is not None:
        for r in env.syslog:
            if r["acc"] >= target: ttt = r["elapsed"]; break
    q = lambda a, p: float(np.quantile(a, p)) if len(a) else None
    return dict(round_s_median=q(dts, 0.5), round_s_p95=q(dts, 0.95), client_completion_s_median=q(comp, 0.5), client_completion_s_p95=q(comp, 0.95), attempts=att, late=late, miss_rate=late / max(att, 1), bytes_ok=ok, bytes_wasted=wa, wasted_share=wa / max(ok + wa, 1), budget_use=(ok + wa) / c["byte_cap"],
                time_to_target_s=ttt, target=target, decision_ms_median=q(dm, 0.5), decision_ms_p95=q(dm, 0.95), decision_share_of_round=(float(np.median(dm)) / 1e3 / float(np.median(dts))) if dm and dts else None, idle_rounds=len(env.syslog) - len(L))


def class_accuracy(env):
    """Accuracy of the final model per class on the evaluation images of the split (10 values)."""
    X, y = env._eval_xy("B")
    with torch.no_grad(): pred = W3.forward(env.model, {k: v[None] for k, v in env.P.items()}, X[None])[0].argmax(1)
    return [float((pred[y == k] == k).float().mean()) if int((y == k).sum()) else None for k in range(10)]
def run_episode(controller, cfg, seed, trace_id, split="dev", device="cuda:0", target=None, redraw=0):
    """redraw > 0 (post hoc variance study): same partition, model initialisation and traces, but the clients' local mini-batches are drawn with another seed."""
    import time
    env = Env(cfg, seed, trace_id, split, device); controller.reset(env.observe()); nrep = 0
    if redraw: env.seed = seed + 100000 * redraw
    while not env.done:
        obs = env.observe(); t0 = time.perf_counter(); prop = controller.act(obs); dms = 1e3 * (time.perf_counter() - t0); act, rep = check(obs, prop); nrep += len(rep); env.repairs = nrep; env.step(act, decision_ms=dms)
    s = env.summary(); s.update(repairs=nrep, seed=seed, trace_id=trace_id, split=split, controller=controller.name, sys=sysmetrics(env, target), curve=[(round(float(a), 2), round(float(b), 4)) for a, _, b in env.curve], n_part=[int(x) for x in env.n_part], n_fail=[int(x) for x in env.n_fail], tiers=list(env.tiers), n_samples=[int(x) for x in env.n], class_acc=class_accuracy(env), slow_classes=list(getattr(env, "slow_classes", []))); return s


def run_oracle(cfg, seed, trace_id, split="dev", device="cuda:0", mode="value", profile="INT4"):
    """Hindsight reference as in passes 3-5. With cfg['oracle_pool'] = m > 0, each round only a random sample of m truly feasible clients is trained
    and considered (a LOWER bound on the full hindsight selector; used at 100-200 clients and for ResNet-18, where the full construction is too slow)."""
    env = Env(cfg, seed, trace_id, split, device); c = env.cfg; fb = env.tab["frame_bytes"][profile]; rng = np.random.default_rng(999 + seed)
    while not env.done:
        obs = env.observe(); cand = [i for i in range(env.N) if feasible(obs, i) and env.completion(i, profile) <= c["deadline_s"]]; kmax = int(min(c["K"], obs["round_budget"] // fb)); sel = []; pre = None
        if c["oracle_pool"] and len(cand) > c["oracle_pool"]: cand = sorted(int(x) for x in rng.permutation(cand)[: c["oracle_pool"]])
        if cand and kmax > 0:
            upd, losses = env._train(cand); q = env.quantized(upd, [profile] * len(cand)); pre = (cand, upd, losses)
            def loss_of(idx):
                w = torch.tensor(env.n[[cand[j] for j in idx]] / env.n[[cand[j] for j in idx]].sum(), device=env.dev, dtype=torch.float32); P = {k: env.P[k] + (w.view(-1, *([1] * (q[k].dim() - 1))) * q[k][idx]).sum(0) for k in env.P}; return env.evaluate(P, "A", True)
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
    s = env.summary(); s.update(seed=seed, trace_id=trace_id, split=split, controller=f"oracle_{mode}", sys=sysmetrics(env)); return s
