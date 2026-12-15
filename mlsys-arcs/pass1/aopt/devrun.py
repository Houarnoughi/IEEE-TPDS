import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from aopt import world as W, controllers as C
def main():
    cfg = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}; dev = sys.argv[2] if len(sys.argv) > 2 else "cuda:0"
    for mk in (lambda: C.StaticTier(), lambda: C.RandomFeasible(1), lambda: C.Greedy(estimates="simple"), lambda: C.Greedy(), lambda: C.CPSAT(), lambda: C.Planner(horizon=4)):
        rs = []; t0 = time.time()
        for s in (100, 101, 102): rs.append(W.run_episode(mk(), cfg, s, s, device=dev))
        m = lambda k: np.mean([r[k] for r in rs]); r = rs[0]
        print(f"{r['controller']:18s} auc {m('auc'):.4f} final {m('final_acc'):.4f} bytes {m('bytes')/1e6:5.1f}MB elapsed {m('elapsed'):5.0f}s rounds {m('rounds'):4.1f} succ {m('successes'):5.1f} fail {m('failures'):4.1f} empty {m('no_contributor_rounds'):3.1f} jain {m('jain'):.2f} dec {m('decision_ms_mean'):6.2f}ms | prof {r['profile_counts']} | {(time.time()-t0)/3:.1f}s/run {r['solver'] if r['solver'] else ''}", flush=True)
main()
