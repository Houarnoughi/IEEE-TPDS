import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world2 as W, controllers2 as C
from math import sqrt
cfg = json.loads(sys.argv[1]); dev = sys.argv[2]; seeds = range(100, 100 + int(sys.argv[3])); names = sys.argv[4].split(","); R = {}
MK = {"static": lambda s: C.StaticTier(), "random": lambda s: C.RandomFeasible(s), "greedy_simple": lambda s: C.Greedy(estimates="simple"), "greedy": lambda s: C.Greedy(), "cpsat": lambda s: C.CPSAT(), "planner4": lambda s: C.Planner(horizon=4), "planner6": lambda s: C.Planner(horizon=6),
      "greedy_leave": lambda s: C.Greedy(dict(w_leave=1.0), name="greedy_leave1")}
for n in names:
    t0 = time.time(); rs = [W.run_episode(MK[n](s), cfg, s, s, device=dev) for s in seeds]; R[n] = np.array([r["auc"] for r in rs]); m = lambda k: np.mean([r[k] for r in rs])
    print(f"{n:14s} auc {100*m('auc'):.2f} (sd {100*R[n].std(ddof=1):.2f}) final {100*m('final_acc'):.1f} MB {m('bytes')/1e6:5.1f} s {m('elapsed'):4.0f} rounds {m('rounds'):3.0f} succ {m('successes'):4.0f} fail {m('failures'):4.1f} empty {m('no_contributor_rounds'):4.1f} distinct {m('distinct_clients'):4.1f} dec {m('decision_ms_mean'):6.1f}ms rep {m('repairs'):.0f} | {rs[0]['profile_counts']} | {(time.time()-t0)/len(rs):.1f}s/run", flush=True)
for a, b in (("greedy", "greedy_simple"), ("cpsat", "greedy"), ("planner4", "cpsat"), ("planner6", "cpsat"), ("greedy_leave", "greedy")):
    if a in R and b in R: d = 100 * (R[a] - R[b]); print(f"   {a} - {b}: {d.mean():+.2f} pp sd {d.std(ddof=1):.2f} hw {2.26*d.std(ddof=1)/sqrt(len(d)):.2f} pos {(d>0).sum()}/{len(d)}")
