"""ARCS-OPT pass 1: common benchmark (CALIBRATED REPLAY).
Real FedAvg training of the profiled workload (MLP 784-256-128-10, 50 local SGD steps, batch 32) on Fashion-MNIST, with per-client
completion times replayed from the physically measured cost table plus exogenous traces (bandwidth, background load, availability).
Traces depend only on trace_id; success depends on the chosen clients and profiles. Nothing here is a physical FL run.
Three separate notions: local arithmetic (FP32 always), model representation (FP32 always), wire encoding (FP32 / INT8 / INT4)."""
from __future__ import annotations
import json, math, os, hashlib
import numpy as np, torch
from . import codec

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.expanduser("~/research/arcs-opt/data/FashionMNIST/raw")
PROF = codec.PROFILES; TIERS = ("ws_gpu", "ws_cpu", "pi5", "pi4", "pi3")
SHAPES = {"w1": (256, 784), "b1": (256,), "w2": (128, 256), "b2": (128,), "w3": (10, 128), "b3": (10,)}

DEFAULT = dict(
    n_clients=24, tier_counts=dict(ws_gpu=2, ws_cpu=2, pi5=6, pi4=8, pi3=6), K=6, deadline_s=5.0, round_bytes=3.0e6, time_budget_s=100.0, byte_cap=25.0e6, max_rounds=60,
    idle_tick_s=1.0, local_steps=50, batch=32, lr=0.05, dirichlet=0.3, overhead_ratio=1.044,
    bw_median=dict(ws_gpu=20.0, ws_cpu=20.0, pi5=3.0, pi4=2.0, pi3=1.2), bw_rho=0.8, bw_sigma=0.6, load_rho=0.8, load_sigma=0.35, p_on_on=0.92, p_off_off=0.6,
    compute_noise=0.05, telemetry_noise=0.10, tokens=False, token_cap=2, token_regen=5, eval_n=10000)


def _idx(path, off):
    return np.frombuffer(open(path, "rb").read(), np.uint8, offset=off)


_DATA = {}
def data(device):
    """Training file: 50,000 client images + 10,000 development-evaluation images. Official test file: held-out evaluation only."""
    if device not in _DATA:
        X = _idx(f"{RAW}/train-images-idx3-ubyte", 16).reshape(-1, 784).astype(np.float32) / 255.0; y = _idx(f"{RAW}/train-labels-idx1-ubyte", 8).astype(np.int64)
        Xt = _idx(f"{RAW}/t10k-images-idx3-ubyte", 16).reshape(-1, 784).astype(np.float32) / 255.0; yt = _idx(f"{RAW}/t10k-labels-idx1-ubyte", 8).astype(np.int64)
        p = np.random.default_rng(12345).permutation(60000); tr, va = p[:50000], p[50000:]; mu, sd = X[tr].mean(), X[tr].std(); f = lambda a: torch.from_numpy((a - mu) / sd).to(device)
        _DATA[device] = dict(Xtr=f(X[tr]), ytr=torch.from_numpy(y[tr]).to(device), Xdev=f(X[va]), ydev=torch.from_numpy(y[va]).to(device), Xtest=f(Xt), ytest=torch.from_numpy(yt).to(device), ytr_np=y[tr])
    return _DATA[device]


def cost_table(path=None):
    """Measured table from the calibration profiling runs: per tier mean/sd train time, per (tier, profile) encode time, frame bytes,
    fixed per-job overhead (completion - train - encode on the LAN, smallest frame), server decode+acceptance time, peak RSS."""
    path = path or f"{HERE}/out/cost_table.json"
    return json.load(open(path))


def forward(P, x):
    h = torch.relu(torch.baddbmm(P["b1"][:, None, :], x, P["w1"].transpose(1, 2))); h = torch.relu(torch.baddbmm(P["b2"][:, None, :], h, P["w2"].transpose(1, 2)))
    return torch.baddbmm(P["b3"][:, None, :], h, P["w3"].transpose(1, 2))


def init_model(seed, device):
    g = torch.Generator().manual_seed(1000 + seed); P = {}
    for k, s in SHAPES.items():
        P[k] = (torch.randn(s, generator=g) * math.sqrt(2.0 / s[1]) if len(s) == 2 else torch.zeros(s)).to(device)
    return P


def gen_traces(cfg, trace_id):
    """Exogenous traces, functions of trace_id only: bandwidth (Mbps), load multiplier, availability, compute noise, telemetry noise."""
    rng = np.random.default_rng(700000 + trace_id); N, T = cfg["n_clients"], cfg["max_rounds"] + 2
    tiers = [t for t in TIERS for _ in range(cfg["tier_counts"][t])]; perm = rng.permutation(N); tiers = [tiers[i] for i in perm]
    mu = np.log([cfg["bw_median"][t] for t in tiers]); rho, sg = cfg["bw_rho"], cfg["bw_sigma"]; x = np.zeros((T, N)); x[0] = rng.normal(0, sg, N)
    for t in range(1, T): x[t] = rho * x[t - 1] + math.sqrt(1 - rho ** 2) * rng.normal(0, sg, N)
    lz = np.zeros((T, N)); lz[0] = rng.normal(0, cfg["load_sigma"], N)
    for t in range(1, T): lz[t] = cfg["load_rho"] * lz[t - 1] + math.sqrt(1 - cfg["load_rho"] ** 2) * rng.normal(0, cfg["load_sigma"], N)
    edge = np.array([t.startswith("pi") for t in tiers]); load = 1.0 + np.where(edge, np.abs(lz) * 2.0, np.abs(lz) * 0.3)
    av = np.zeros((T, N), bool); av[0] = rng.random(N) < 0.85
    for t in range(1, T): av[t] = np.where(av[t - 1], rng.random(N) < cfg["p_on_on"], rng.random(N) > cfg["p_off_off"])
    return dict(tiers=tiers, bw=np.exp(mu + x), logbw_mu=mu, load=load, avail=av, cnoise=np.exp(rng.normal(0, cfg["compute_noise"], (T, N))), tnoise=np.exp(rng.normal(0, cfg["telemetry_noise"], (T, N))))


def partition(cfg, seed, ytr):
    rng = np.random.default_rng(300000 + seed); N = cfg["n_clients"]; sizes = rng.lognormal(0, 0.5, N); sizes = np.maximum(300, (sizes / sizes.sum() * 40000)).astype(int)
    by = [rng.permutation(np.flatnonzero(ytr == c)) for c in range(10)]; ptr = [0] * 10; out = []
    for i in range(N):
        pc = rng.dirichlet([cfg["dirichlet"]] * 10); cnt = rng.multinomial(sizes[i], pc); idx = []
        for c in range(10):
            take = by[c][ptr[c]: ptr[c] + cnt[c]]
            if len(take) < cnt[c]: ptr[c] = 0; take = by[c][:cnt[c]]
            ptr[c] += cnt[c]; idx.append(take)
        out.append(np.concatenate(idx))
    return out


class Env:
    def __init__(self, cfg, seed, trace_id, split="dev", device="cuda:0", table=None):
        self.cfg = dict(DEFAULT); self.cfg.update(cfg or {}); c = self.cfg; self.seed, self.trace_id, self.split, self.dev = seed, trace_id, split, device
        self.tab = table or cost_table(); self.D = data(device); self.tr = gen_traces(c, trace_id); self.N = c["n_clients"]; self.tiers = self.tr["tiers"]
        self.parts = [torch.from_numpy(p).to(device) for p in partition(c, seed, self.D["ytr_np"])]; self.n = np.array([len(p) for p in self.parts], float)
        self.P = init_model(seed, device); self.t = 0; self.elapsed = 0.0; self.bytes = 0.0; self.tokens = np.full(self.N, c["token_cap"], int); self.last_loss = np.full(self.N, math.log(10.0)); self.last_part = np.full(self.N, -1, int)
        self.n_part = np.zeros(self.N, int); self.n_fail = np.zeros(self.N, int); self.log = []; self.curve = [(0.0, 0.0, self.evaluate())]; self.done = False; self.fail_causes = {"deadline": 0}; self.repairs = 0
        e = self.D["Xdev"] if split == "dev" else self.D["Xtest"]; assert len(e) >= c["eval_n"]

    # ---------------- learning
    def evaluate(self):
        X, y = (self.D["Xdev"], self.D["ydev"]) if self.split == "dev" else (self.D["Xtest"], self.D["ytest"]); n = self.cfg["eval_n"]
        with torch.no_grad(): return float((forward({k: v[None] for k, v in self.P.items()}, X[None, :n])[0].argmax(1) == y[:n]).float().mean())

    def _train(self, clients):
        c = self.cfg; S = len(clients); P = {k: v[None].repeat(S, *([1] * v.dim())).clone().requires_grad_(True) for k, v in self.P.items()}; losses = torch.zeros(S, device=self.dev)
        idx = []
        for i in clients:
            g = torch.Generator().manual_seed(int(hashlib.sha256(f"{self.seed}|{self.t}|{i}".encode()).hexdigest()[:12], 16)); idx.append(self.parts[i][torch.randint(len(self.parts[i]), (c["local_steps"], c["batch"]), generator=g).to(self.dev)])
        idx = torch.stack(idx)                                                      # S, steps, batch
        for s in range(c["local_steps"]):
            x = self.D["Xtr"][idx[:, s]]; y = self.D["ytr"][idx[:, s]]; lg = forward(P, x); l = torch.nn.functional.cross_entropy(lg.reshape(-1, 10), y.reshape(-1), reduction="none").reshape(S, -1).mean(1)
            gr = torch.autograd.grad(l.sum(), list(P.values()))
            with torch.no_grad():
                for p, g_ in zip(P.values(), gr): p -= c["lr"] * g_
                losses += l.detach()
        return {k: (v.detach() - self.P[k][None]) for k, v in P.items()}, (losses / c["local_steps"]).cpu().numpy()

    # ---------------- timing (replay of the measured table under the exogenous traces)
    def completion(self, i, p, t=None):
        t = self.t if t is None else t; tier = self.tiers[i]; T = self.tab["tiers"][tier]; fb = self.tab["frame_bytes"][p]
        return T["train_s"] * self.tr["load"][t, i] * self.tr["cnoise"][t, i] + T["encode_s"][p] + T["fixed_s"] + self.cfg["overhead_ratio"] * 8.0 * fb / (self.tr["bw"][t, i] * 1e6)

    # ---------------- interface
    def observe(self):
        """Only information available at decision time: check-in availability, tokens, heartbeat telemetry from the previous round, last
        reported loss, sizes, counters, the measured cost table and the remaining budgets. No realised current or future trace values."""
        c = self.cfg; t = self.t; tp = max(t - 1, 0)
        return dict(round=t, N=self.N, tiers=list(self.tiers), avail=self.tr["avail"][t].copy(), tokens=(self.tokens.copy() if c["tokens"] else np.full(self.N, 99)), bw_obs=self.tr["bw"][tp] * self.tr["tnoise"][tp],
                    load_obs=self.tr["load"][tp].copy(), n=self.n.copy(), last_loss=self.last_loss.copy(), age=np.where(self.last_part < 0, 10, np.minimum(t - self.last_part, 10)), n_part=self.n_part.copy(),
                    acc=self.curve[-1][2], time_left=c["time_budget_s"] - self.elapsed, bytes_left=c["byte_cap"] - self.bytes, cfg=c, table=self.tab, logbw_mu=self.tr["logbw_mu"])

    def step(self, action):
        """action: ordered list of (client, profile), already passed through check(). Returns a dict of what happened."""
        c = self.cfg; t = self.t; assert not self.done; succ, fail, tmax, rb = [], [], 0.0, 0.0
        for i, p in action:
            T = self.completion(i, p); fb = self.tab["frame_bytes"][p]
            if c["tokens"]: self.tokens[i] -= 1
            if T <= c["deadline_s"]: succ.append((i, p)); rb += fb; tmax = max(tmax, T)
            else:                                                                   # failed attempt: bytes sent before the deadline and the full deadline are charged
                tx0 = T - c["overhead_ratio"] * 8.0 * fb / (self.tr["bw"][t, i] * 1e6); frac = max(0.0, min(1.0, (c["deadline_s"] - tx0) / max(T - tx0, 1e-9))); rb += fb * frac; tmax = c["deadline_s"]; fail.append((i, p)); self.n_fail[i] += 1; self.fail_causes["deadline"] += 1
        if succ:
            cl = [i for i, _ in succ]; upd, losses = self._train(cl); w = torch.tensor(self.n[cl] / self.n[cl].sum(), device=self.dev, dtype=torch.float32)
            for k in self.P:
                q = torch.stack([codec.roundtrip(upd[k][j], p) for j, (_, p) in enumerate(succ)]); self.P[k] = self.P[k] + (w.view(-1, *([1] * (q.dim() - 1))) * q).sum(0)
            for j, i in enumerate(cl): self.last_loss[i] = losses[j]; self.last_part[i] = t; self.n_part[i] += 1
        dt = (tmax + self.tab["server_accept_s"] * len(succ)) if action else c["idle_tick_s"]             # concurrent clients: elapsed = slowest (or the deadline), not a sum
        self.elapsed += dt; self.bytes += rb; self.t += 1
        if c["tokens"] and self.t % c["token_regen"] == 0: self.tokens = np.minimum(self.tokens + 1, c["token_cap"])
        acc = self.evaluate() if succ else self.curve[-1][2]; self.curve.append((self.elapsed, self.bytes, acc))
        rec = dict(round=t, selected=[(int(i), p) for i, p in action], success=[(int(i), p) for i, p in succ], failed=[(int(i), p) for i, p in fail], dt=dt, bytes=rb, acc=acc, no_contributor=not succ)
        self.log.append(rec); self.done = self.elapsed >= c["time_budget_s"] or (c["byte_cap"] - self.bytes) < self.tab["frame_bytes"]["INT4"] or self.t >= c["max_rounds"]; return rec

    def summary(self):
        """AUC = time-average accuracy over the common time budget (last value held; curve clipped at the budget and at the byte cap)."""
        c = self.cfg; TB = c["time_budget_s"]; area = 0.0; pt, pa = 0.0, self.curve[0][2]; final = pa; t_target = b_target = None
        for (tt, bb, aa) in self.curve[1:]:
            if tt > TB or bb > c["byte_cap"] * 1.0000001:
                break
            area += pa * (tt - pt); pt, pa = tt, aa; final = aa
            if t_target is None and aa >= c.get("target_acc", 0.75): t_target, b_target = tt, bb
        area += pa * max(0.0, TB - pt)
        return dict(auc=area / TB, final_acc=final, bytes=min(self.bytes, c["byte_cap"]), elapsed=self.elapsed, rounds=self.t, t_target=t_target, b_target=b_target, successes=int(self.n_part.sum()), failures=int(self.n_fail.sum()),
                    no_contributor_rounds=sum(r["no_contributor"] for r in self.log), jain=float(self.n_part.sum() ** 2 / (self.N * (self.n_part ** 2).sum() + 1e-9)), part_by_tier={t: int(sum(self.n_part[i] for i in range(self.N) if self.tiers[i] == t)) for t in TIERS},
                    profile_counts={p: sum(1 for r in self.log for _, q in r["success"] if q == p) for p in PROF}, repairs=self.repairs)


def check(obs, action):
    """Common feasibility checker / repair, applied to every controller's proposal. Returns (repaired ordered action, list of repairs).
    Hard constraints: client available, token left, at most one profile per client, at most K clients, round byte budget, remaining byte cap."""
    c = obs["cfg"]; fb = obs["table"]["frame_bytes"]; out = []; rep = []; used = set(); b = 0.0
    for i, p in action:
        i = int(i)
        if p not in PROF or not (0 <= i < obs["N"]): rep.append(("invalid", i, p)); continue
        if i in used: rep.append(("duplicate", i, p)); continue
        if not obs["avail"][i]: rep.append(("unavailable", i, p)); continue
        if obs["tokens"][i] <= 0: rep.append(("no_token", i, p)); continue
        if len(out) >= c["K"]: rep.append(("over_K", i, p)); continue
        if b + fb[p] > min(c["round_bytes"], obs["bytes_left"]) + 1e-6: rep.append(("over_bytes", i, p)); continue
        out.append((i, p)); used.add(i); b += fb[p]
    return out, rep


def run_episode(controller, cfg, seed, trace_id, split="dev", device="cuda:0", table=None, keep_log=False):
    import time
    env = Env(cfg, seed, trace_id, split, device, table); controller.reset(env.observe()); lat = []; nrep = 0
    while not env.done:
        obs = env.observe(); t0 = time.perf_counter(); prop = controller.act(obs); lat.append(time.perf_counter() - t0); act, rep = check(obs, prop); nrep += len(rep); env.repairs = nrep; rec = env.step(act)
        if hasattr(controller, "feedback"): controller.feedback(obs, act, rec)
    s = env.summary(); s.update(decision_ms_mean=1e3 * float(np.mean(lat)), decision_ms_max=1e3 * float(np.max(lat)), repairs=nrep, seed=seed, trace_id=trace_id, split=split, controller=getattr(controller, "name", type(controller).__name__),
                                solver=getattr(controller, "stats", lambda: {})())
    if keep_log: s["log"] = env.log; s["curve"] = env.curve
    return s
