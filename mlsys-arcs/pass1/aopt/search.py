"""Track B: offline multi-objective policy search over one compact scheduler family (Greedy with measured estimates).
Parameters theta in [0,1]^6 -> (w_b, w_r, w_d, q8, q4, margin). Objectives: time-average accuracy (maximise) and transmitted bytes (minimise)
under the shared time budget (no byte cap). One EXPENSIVE EVALUATION = one theta evaluated on the declared seed/trace bundle (len(bundle) FL runs).
Methods: random search; GA = NSGA-II; PSO = multi-objective PSO with a non-dominated archive; MOBO = Gaussian-process ParEGO-type Bayesian
optimisation (random augmented-Chebyshev scalarisations, expected improvement over a noise-aware incumbent). BoTorch is not installed, so this
is NOT qLogNEHVI / qLogNParEGO; it is a from-scratch GP-based MOBO and is named as such."""
from __future__ import annotations
import json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aopt import world as W, controllers as C

DIM = 6; LO = np.array([0.0, 0.0, 0.0, 0.5, 0.2, 0.0]); HI = np.array([1.5, 1.0, 2.0, 1.0, 1.0, 0.4]); NAMES = ("w_b", "w_r", "w_d", "q8", "q4", "margin")
AUC_REF, AUC_TOP, BYTES_REF = 0.50, 0.85, 80.0e6                 # fixed normalisation and hypervolume reference (set before any held-out run)
def decode(theta): v = LO + np.clip(np.asarray(theta, float), 0, 1) * (HI - LO); return dict(zip(NAMES, [float(x) for x in v]))
def encode_w(w): return (np.array([w[k] for k in NAMES]) - LO) / (HI - LO)
def norm(auc, by): return np.array([(auc - AUC_REF) / (AUC_TOP - AUC_REF), 1.0 - by / BYTES_REF])       # both to maximise; reference point = (0, 0)


def eval_theta(args):
    theta, bundle, cfg, split, dev = args; t0 = time.time(); rs = [W.run_episode(C.Greedy(decode(theta), "measured", name="greedy_theta"), cfg, s, tr, split=split, device=dev) for s, tr in bundle]
    return dict(theta=[float(x) for x in theta], auc=float(np.mean([r["auc"] for r in rs])), bytes=float(np.mean([r["bytes"] for r in rs])), final_acc=float(np.mean([r["final_acc"] for r in rs])),
                per_run=[dict(seed=r["seed"], auc=r["auc"], bytes=r["bytes"], final_acc=r["final_acc"], failures=r["failures"], successes=r["successes"]) for r in rs], fl_runs=len(rs), seconds=time.time() - t0)


def nondominated(F):
    """F: (n,2) to maximise. Returns boolean mask."""
    F = np.asarray(F); n = len(F); keep = np.ones(n, bool)
    for i in range(n):
        if keep[i]: keep[i] = not np.any(np.all(F >= F[i], 1) & np.any(F > F[i], 1))
    return keep


def hypervolume(F):
    F = np.asarray(F); F = F[np.all(F > 0, 1)]
    if len(F) == 0: return 0.0
    F = F[nondominated(F)]; F = F[np.argsort(-F[:, 0])]; hv = 0.0; py = 0.0
    for x, y in F:
        if y > py: hv += x * (y - py); py = y
    return float(hv)


class Budget:
    """Counts expensive evaluations, FL runs, duplicates/cache hits and optimizer overhead for one optimizer run."""
    def __init__(self, pool, bundle, cfg, split, n_max, devs=("cuda:0", "cuda:1")):
        self.pool, self.bundle, self.cfg, self.split, self.n_max, self.devs = pool, bundle, cfg, split, n_max, devs; self.hist = []; self.cache = {}; self.cache_hits = 0; self.t0 = time.time(); self.eval_wall = 0.0
    def left(self): return self.n_max - len(self.hist)
    def evaluate(self, thetas):
        thetas = [np.clip(np.asarray(t, float), 0, 1) for t in thetas][: self.left()]; keys = [tuple(np.round(t, 6)) for t in thetas]; new = [(k, t) for k, t in zip(keys, thetas) if k not in self.cache]; uniq = {}
        for k, t in new: uniq.setdefault(k, t)
        t0 = time.time(); res = self.pool.map(eval_theta, [(t, self.bundle, self.cfg, self.split, self.devs[j % len(self.devs)]) for j, t in enumerate(uniq.values())]) if uniq else []; self.eval_wall += time.time() - t0
        for k, r in zip(uniq, res): self.cache[k] = r
        out = []; fresh = set(uniq)
        for k in keys:
            r = dict(self.cache[k]); r["cache_hit"] = bool(k not in fresh); fresh.discard(k); self.cache_hits += r["cache_hit"]
            r["n"] = len(self.hist) + 1; r["elapsed_s"] = time.time() - self.t0; self.hist.append(r); out.append(r)          # a duplicate proposal still consumes one evaluation of the budget
        return out
    def F(self): return np.array([norm(r["auc"], r["bytes"]) for r in self.hist])
    def X(self): return np.array([r["theta"] for r in self.hist])


def lhs(n, rng): return (np.stack([rng.permutation(n) for _ in range(DIM)], 1) + rng.random((n, DIM))) / n


def run_random(B, rng, init):
    B.evaluate(init)
    while B.left() > 0: B.evaluate(rng.random((min(12, B.left()), DIM)))


def _crowd(F):
    n = len(F); d = np.zeros(n)
    for m in range(F.shape[1]):
        o = np.argsort(F[:, m]); d[o[0]] = d[o[-1]] = np.inf; rngm = F[o[-1], m] - F[o[0], m] + 1e-12
        for j in range(1, n - 1): d[o[j]] += (F[o[j + 1], m] - F[o[j - 1], m]) / rngm
    return d


def _rank(F):
    r = np.zeros(len(F), int); rem = np.arange(len(F)); k = 0
    while len(rem):
        nd = nondominated(F[rem]); r[rem[nd]] = k; rem = rem[~nd]; k += 1
    return r


def run_nsga2(B, rng, init, pop=12, eta_c=15.0, eta_m=20.0, pm=1.0 / DIM):
    """NSGA-II: binary tournament on (rank, crowding), simulated binary crossover, polynomial mutation, elitist (mu + lambda) survival."""
    res = B.evaluate(init); X = np.array([r["theta"] for r in res]); F = np.array([norm(r["auc"], r["bytes"]) for r in res])
    while B.left() > 0:
        rk = _rank(F); cd = np.zeros(len(F))
        for k in np.unique(rk): cd[rk == k] = _crowd(F[rk == k])
        def tour():
            a, b = rng.integers(len(X), size=2); return a if (rk[a], -cd[a]) < (rk[b], -cd[b]) else b
        kids = []
        while len(kids) < min(pop, B.left()):
            p1, p2 = X[tour()], X[tour()]; u = rng.random(DIM); beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta_c + 1)), (1 / (2 * (1 - u))) ** (1 / (eta_c + 1))); c = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
            mut = rng.random(DIM) < pm; u2 = rng.random(DIM); delta = np.where(u2 < 0.5, (2 * u2) ** (1 / (eta_m + 1)) - 1, 1 - (2 * (1 - u2)) ** (1 / (eta_m + 1))); kids.append(np.clip(c + mut * delta, 0, 1))
        res = B.evaluate(kids); X = np.vstack([X, [r["theta"] for r in res]]); F = np.vstack([F, [norm(r["auc"], r["bytes"]) for r in res]])
        rk = _rank(F); keep = []
        for k in np.unique(rk):
            idx = np.flatnonzero(rk == k)
            if len(keep) + len(idx) <= pop: keep += list(idx)
            else: keep += list(idx[np.argsort(-_crowd(F[idx]))][: pop - len(keep)]); break
        X, F = X[keep], F[keep]


def run_mopso(B, rng, init, w=0.5, c1=1.5, c2=1.5):
    """Multi-objective PSO: swarm = the initial design; personal bests by dominance; leaders drawn from the non-dominated archive with
    probability proportional to crowding distance; velocity clamped to +-0.3; positions clipped to the box."""
    res = B.evaluate(init); X = np.array([r["theta"] for r in res]); F = np.array([norm(r["auc"], r["bytes"]) for r in res]); V = rng.uniform(-0.1, 0.1, X.shape); PX, PF = X.copy(), F.copy(); AX, AF = X.copy(), F.copy()
    while B.left() > 0:
        nd = nondominated(AF); AX, AF = AX[nd], AF[nd]; cd = _crowd(AF) if len(AF) > 2 else np.ones(len(AF)); cd = np.where(np.isinf(cd), 2 * (cd[~np.isinf(cd)].max() if np.any(~np.isinf(cd)) else 1.0), cd) + 1e-9
        lead = AX[rng.choice(len(AX), size=len(X), p=cd / cd.sum())]; V = np.clip(w * V + c1 * rng.random(X.shape) * (PX - X) + c2 * rng.random(X.shape) * (lead - X), -0.3, 0.3); X = np.clip(X + V, 0, 1)
        n = min(len(X), B.left()); res = B.evaluate(X[:n]); Fn = np.array([norm(r["auc"], r["bytes"]) for r in res])
        for j in range(n):
            if np.all(Fn[j] >= PF[j]) and np.any(Fn[j] > PF[j]) or (not np.all(PF[j] >= Fn[j]) and rng.random() < 0.5): PX[j], PF[j] = X[j].copy(), Fn[j]
        AX = np.vstack([AX, X[:n]]); AF = np.vstack([AF, Fn])


class GP:
    """Exact GP regression, Matern-5/2 ARD kernel, constant mean, learned noise; hyperparameters by Adam on the marginal likelihood."""
    def __init__(self, X, y, iters=150):
        self.X = torch.tensor(X, dtype=torch.float64); self.mu = float(np.mean(y)); self.sd = float(np.std(y) + 1e-9); self.y = torch.tensor((y - self.mu) / self.sd, dtype=torch.float64)
        self.ll = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True); self.lo = torch.zeros((), dtype=torch.float64, requires_grad=True); self.ln = torch.tensor(-3.0, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([self.ll, self.lo, self.ln], lr=0.05)
        for _ in range(iters):
            opt.zero_grad(); K = self._k(self.X, self.X) + (torch.exp(self.ln).clamp(1e-4, 1.0) + 1e-6) * torch.eye(len(self.X), dtype=torch.float64); L = torch.linalg.cholesky(K); a = torch.cholesky_solve(self.y[:, None], L)
            nll = 0.5 * (self.y[:, None] * a).sum() + torch.log(torch.diagonal(L)).sum() + 0.5 * ((self.ll - math.log(0.5)) ** 2).sum() * 0.1; nll.backward(); opt.step()
        with torch.no_grad():
            K = self._k(self.X, self.X) + (torch.exp(self.ln).clamp(1e-4, 1.0) + 1e-6) * torch.eye(len(self.X), dtype=torch.float64); self.L = torch.linalg.cholesky(K); self.a = torch.cholesky_solve(self.y[:, None], self.L)
    def _k(self, A, B):
        l = torch.exp(self.ll).clamp(0.05, 10.0); d = torch.cdist(A / l, B / l).clamp_min(1e-9); s5 = math.sqrt(5.0) * d; return torch.exp(self.lo) * (1 + s5 + s5 ** 2 / 3.0) * torch.exp(-s5)
    def predict(self, Xs):
        with torch.no_grad():
            Xs = torch.tensor(Xs, dtype=torch.float64); Ks = self._k(Xs, self.X); m = (Ks @ self.a)[:, 0]; v = torch.cholesky_solve(Ks.T, self.L); var = (torch.exp(self.lo) - (Ks * v.T).sum(1)).clamp_min(1e-10)
            return m.numpy() * self.sd + self.mu, np.sqrt(var.numpy()) * self.sd


def run_mobo(B, rng, init, batch=4, n_cand=3000, rho=0.05):
    """GP-based ParEGO-type MOBO. Each proposal: draw a weight vector, scalarise all observed normalised objectives with the augmented
    Chebyshev function, fit a GP, and maximise expected improvement over the best POSTERIOR MEAN at observed points (noise-aware incumbent)
    on random + locally perturbed candidates. Proposals of one batch use different weights and exclude near-duplicates."""
    B.evaluate(init)
    while B.left() > 0:
        X = B.X(); F = B.F(); props = []
        for b in range(min(batch, B.left())):
            lam = rng.dirichlet([1.0, 1.0]); s = -np.max(lam * (1.0 - F), 1) - rho * np.sum(lam * (1.0 - F), 1)             # to maximise
            gp = GP(X, s); best_mean = gp.predict(X)[0].max(); nd = X[nondominated(F)]
            cand = np.vstack([rng.random((n_cand, DIM)), np.clip(nd[rng.integers(len(nd), size=n_cand // 2)] + rng.normal(0, 0.08, (n_cand // 2, DIM)), 0, 1)]); m, sd = gp.predict(cand); z = (m - best_mean) / sd
            ei = sd * (z * 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2))) + np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi))
            for p in props: ei[np.linalg.norm(cand - p, axis=1) < 0.05] = -1
            props.append(cand[int(np.argmax(ei))])
        B.evaluate(props)


METHODS = dict(random=run_random, ga_nsga2=run_nsga2, pso_mopso=run_mopso, mobo_gp_parego=run_mobo)


def finalists(hist, anchor_auc):
    """Equal rule for every method, from development values only: (a) highest AUC, (b) knee = largest sum of normalised objectives,
    (c) fewest bytes among points with AUC >= anchor AUC - 0.01 (fallback: fewest bytes on the front)."""
    F = np.array([norm(r["auc"], r["bytes"]) for r in hist]); nd = np.flatnonzero(nondominated(F)); a = nd[np.argmax(F[nd, 0])]; k = nd[np.argmax(F[nd].sum(1))]
    ok = [i for i in nd if hist[i]["auc"] >= anchor_auc - 0.01]; c = (ok or list(nd))[int(np.argmax(F[ok or list(nd), 1]))]
    return {"max_auc": hist[a]["theta"], "knee": hist[k]["theta"], "min_bytes_at_anchor_quality": hist[c]["theta"]}


def main():
    import multiprocessing as mp
    method, oseed, n_max, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; man = json.load(open(sys.argv[5])); tb = man["track_b"]
    if os.path.exists(out): print("exists, skipped"); return
    ctx = mp.get_context("spawn"); pool = ctx.Pool(int(sys.argv[6]) if len(sys.argv) > 6 else 4); B = Budget(pool, [tuple(x) for x in tb["dev_bundle"]], tb["cfg"], "dev", n_max)
    init = lhs(tb["n_init"], np.random.default_rng(5000 + oseed)); rng = np.random.default_rng(6000 + 17 * oseed + sum(map(ord, method))); t0 = time.time(); METHODS[method](B, rng, init)
    F = B.F(); hv = [hypervolume(F[: i + 1]) for i in range(len(F))]
    json.dump(dict(method=method, optimizer_seed=oseed, n_evaluations=len(B.hist), n_init=tb["n_init"], fl_runs=sum(r["fl_runs"] for r in B.cache.values()), unique_evaluations=len(B.cache), cache_hits=B.cache_hits,
                   wall_s=time.time() - t0, evaluation_wall_s=B.eval_wall, optimizer_overhead_s=time.time() - t0 - B.eval_wall, hv_curve=hv, history=B.hist), open(out, "w")); pool.close(); print(method, oseed, "HV %.4f" % hv[-1], "%.0fs" % (time.time() - t0))
if __name__ == "__main__": main()
