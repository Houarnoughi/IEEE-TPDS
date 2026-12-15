"""Pass-2 Track B: offline multi-objective policy search with standard implementations.
Scheduler family: the common greedy decoder with theta in [0,1]^5 -> (w_b, w_r, w_d, q8, q4). Objectives: time-average accuracy (max) and
transmitted bytes (min) under the shared time budget (no byte cap, pacing off). One expensive evaluation = one theta on the 3-run dev bundle.
Methods: random | nsga2_pymoo (pymoo NSGA-II, ask/tell) | mopso (pass-1 from-scratch multi-objective PSO; pymoo has no multi-objective PSO) |
qlognehvi (BoTorch qLogNoisyExpectedHypervolumeImprovement on independent SingleTaskGPs) | cross-checks: nsga2_scratch, parego_scratch (pass-1 code)."""
from __future__ import annotations
import json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world2 as W, controllers2 as C
sys.path.insert(0, os.path.expanduser("~/mlsys-arcs/pass1")); from aopt import search as S1          # read-only reuse of pass-1 optimizers for cross-checks
DIM = 5; LO = np.array([0.0, 0.0, 0.0, 0.5, 0.2]); HI = np.array([1.5, 1.0, 2.0, 1.0, 1.0]); NAMES = ("w_b", "w_r", "w_d", "q8", "q4")
AUC_REF, AUC_TOP, BYTES_REF = 0.50, 0.85, 40.0e6          # normalisation and hypervolume reference, fixed in the manifest before any held-out run
def decode(theta): v = LO + np.clip(np.asarray(theta, float), 0, 1) * (HI - LO); return dict(zip(NAMES, [float(x) for x in v]))
def encode_w(w): return (np.array([w[k] for k in NAMES]) - LO) / (HI - LO)
def norm(auc, by): return np.array([(auc - AUC_REF) / (AUC_TOP - AUC_REF), 1.0 - by / BYTES_REF])
S1.DIM = DIM; S1.norm = norm                              # make the reused pass-1 optimizers work in this space and normalisation
hypervolume, nondominated, lhs = S1.hypervolume, S1.nondominated, S1.lhs


def eval_theta(args):
    theta, bundle, cfg, split, dev = args; t0 = time.time(); rs = [W.run_episode(C.Greedy(decode(theta), name="greedy_theta"), cfg, s, tr, split=split, device=dev) for s, tr in bundle]
    return dict(theta=[float(x) for x in theta], auc=float(np.mean([r["auc"] for r in rs])), bytes=float(np.mean([r["bytes"] for r in rs])), final_acc=float(np.mean([r["final_acc"] for r in rs])),
                per_run=[dict(seed=r["seed"], auc=r["auc"], bytes=r["bytes"], failures=r["failures"], successes=r["successes"]) for r in rs], fl_runs=len(rs), seconds=time.time() - t0)


class Budget(S1.Budget):
    def evaluate(self, thetas):
        thetas = [np.clip(np.asarray(t, float), 0, 1) for t in thetas][: self.left()]; keys = [tuple(np.round(t, 6)) for t in thetas]; uniq = {}
        for k, t in zip(keys, thetas):
            if k not in self.cache: uniq.setdefault(k, t)
        t0 = time.time(); res = self.pool.map(eval_theta, [(t, self.bundle, self.cfg, self.split, self.devs[j % len(self.devs)]) for j, t in enumerate(uniq.values())]) if uniq else []; self.eval_wall += time.time() - t0
        for k, r in zip(uniq, res): self.cache[k] = r
        out = []; fresh = set(uniq)
        for k in keys:
            r = dict(self.cache[k]); r["cache_hit"] = bool(k not in fresh); fresh.discard(k); self.cache_hits += r["cache_hit"]; r["n"] = len(self.hist) + 1; r["elapsed_s"] = time.time() - self.t0; self.hist.append(r); out.append(r)
        return out
    def F(self): return np.array([norm(r["auc"], r["bytes"]) for r in self.hist])


def run_nsga2_pymoo(B, rng, init, pop=12):
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.core.evaluator import Evaluator
    from pymoo.core.termination import NoTermination
    from pymoo.problems.static import StaticProblem
    prob = Problem(n_var=DIM, n_obj=2, xl=np.zeros(DIM), xu=np.ones(DIM)); alg = NSGA2(pop_size=pop, sampling=np.asarray(init), eliminate_duplicates=True); alg.setup(prob, termination=NoTermination(), seed=int(rng.integers(1 << 30)), verbose=False)
    while B.left() > 0:
        P = alg.ask(); X = P.get("X")[: B.left()]; res = B.evaluate(X); F = -np.array([norm(r["auc"], r["bytes"]) for r in res])
        if len(res) < len(P): break
        Evaluator().eval(StaticProblem(prob, F=F), P); alg.tell(infills=P)


def run_qlognehvi(B, rng, init, q=4):
    from botorch.models import SingleTaskGP, ModelListGP
    from botorch.models.transforms import Standardize
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import SumMarginalLogLikelihood
    from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
    from botorch.optim import optimize_acqf
    from botorch.sampling.normal import SobolQMCNormalSampler
    B.evaluate(init); torch.manual_seed(int(rng.integers(1 << 30))); dt = torch.double
    while B.left() > 0:
        X = torch.tensor(B.X(), dtype=dt); Y = torch.tensor(B.F(), dtype=dt); model = ModelListGP(*[SingleTaskGP(X, Y[:, j:j + 1], outcome_transform=Standardize(m=1)) for j in range(2)]); fit_gpytorch_mll(SumMarginalLogLikelihood(model.likelihood, model))
        acq = qLogNoisyExpectedHypervolumeImprovement(model=model, ref_point=[0.0, 0.0], X_baseline=X, prune_baseline=True, sampler=SobolQMCNormalSampler(sample_shape=torch.Size([64])))
        cand, _ = optimize_acqf(acq, bounds=torch.stack([torch.zeros(DIM, dtype=dt), torch.ones(DIM, dtype=dt)]), q=min(q, B.left()), num_restarts=6, raw_samples=128, sequential=True, options={"maxiter": 80}); B.evaluate(cand.detach().numpy())


METHODS = dict(random=S1.run_random, nsga2_pymoo=run_nsga2_pymoo, mopso=S1.run_mopso, qlognehvi=run_qlognehvi, nsga2_scratch=S1.run_nsga2, parego_scratch=S1.run_mobo)


def finalists(hist, anchor):
    """Frozen rule (development values only): F1 = highest AUC among evaluated points whose bytes <= anchor bytes; F2 = fewest bytes among points whose
    AUC >= anchor AUC. If no point qualifies the anchor itself is the finalist."""
    f1 = [h for h in hist if h["bytes"] <= anchor["bytes"]]; f2 = [h for h in hist if h["auc"] >= anchor["auc"]]
    return {"best_auc_within_anchor_bytes": (max(f1, key=lambda h: h["auc"])["theta"] if f1 else anchor["theta"]), "fewest_bytes_at_anchor_auc": (min(f2, key=lambda h: h["bytes"])["theta"] if f2 else anchor["theta"])}


def main():
    import multiprocessing as mp
    method, oseed, out, man = sys.argv[1], int(sys.argv[2]), sys.argv[3], json.load(open(sys.argv[4])); tb = man["track_b"]
    if os.path.exists(out): print("exists, skipped"); return
    pool = mp.get_context("spawn").Pool(int(sys.argv[5]) if len(sys.argv) > 5 else 4); B = Budget(pool, [tuple(x) for x in tb["dev_bundle"]], tb["cfg"], "dev", tb["n_max"])
    init = lhs(tb["n_init"], np.random.default_rng(5000 + oseed)); rng = np.random.default_rng(6000 + 17 * oseed + sum(map(ord, method))); t0 = time.time(); METHODS[method](B, rng, init)
    F = B.F(); hv = [hypervolume(F[: i + 1]) for i in range(len(F))]
    json.dump(dict(method=method, optimizer_seed=oseed, n_evaluations=len(B.hist), n_init=tb["n_init"], fl_runs=sum(r["fl_runs"] for r in B.cache.values()), unique_evaluations=len(B.cache), cache_hits=B.cache_hits, wall_s=time.time() - t0,
                   evaluation_wall_s=B.eval_wall, optimizer_overhead_s=time.time() - t0 - B.eval_wall, hv_curve=hv, history=B.hist), open(out, "w")); pool.close(); print(method, oseed, "n", len(B.hist), "HV %.4f" % hv[-1], "%.0fs" % (time.time() - t0), flush=True)
if __name__ == "__main__": main()
