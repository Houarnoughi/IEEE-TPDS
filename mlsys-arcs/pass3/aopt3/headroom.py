"""Step 1-2: headroom on development seeds. Arms scored on evaluation half B: greedy with the pass-2 proxy; random among truly feasible clients (INT4);
the counterfactual oracle (realised marginal value on half A). Usage: headroom.py <regime-name> <gpu> [n_seeds]"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world3 as W, controllers3 as C
from math import sqrt
REG = json.load(open(f"{W.HERE}/manifests/REGIMES_v1.json"))["regimes"]; name = sys.argv[1]; dev = f"cuda:{sys.argv[2]}"; n = int(sys.argv[3]) if len(sys.argv) > 3 else 10; cfg = REG[name]; SEEDS = range(100, 100 + n); R = {}
for arm, fn in (("greedy_proxy", lambda s: W.run_episode(C.Greedy("proxy"), cfg, s, s, "dev", dev)), ("random_feasible", lambda s: W.run_oracle(cfg, s, s, "dev", dev, mode="random")), ("oracle_value", lambda s: W.run_oracle(cfg, s, s, "dev", dev, mode="value"))):
    rs = [fn(s) for s in SEEDS]; R[arm] = rs; print(f"{name:14s} {arm:16s} AUC {100*np.mean([r['auc'] for r in rs]):.2f} (SD {100*np.std([r['auc'] for r in rs], ddof=1):.2f}) final {100*np.mean([r['final_acc'] for r in rs]):.1f} succ {np.mean([r['successes'] for r in rs]):.0f} MB {np.mean([r['bytes'] for r in rs])/1e6:.1f} rounds {np.mean([r['rounds'] for r in rs]):.0f} bad-share {np.mean([r['bad_share_of_successes'] for r in rs]):.2f}", flush=True)
out = dict(regime=name, cfg=cfg, auc={k: [r["auc"] for r in v] for k, v in R.items()}, final={k: [r["final_acc"] for r in v] for k, v in R.items()}, contrasts={})
T = {5: 2.571, 7: 2.365, 9: 2.262, 19: 2.093}
for a, b in (("oracle_value", "greedy_proxy"), ("oracle_value", "random_feasible"), ("greedy_proxy", "random_feasible")):
    d = 100 * (np.array(out["auc"][a]) - np.array(out["auc"][b])); hw = T.get(len(d) - 1, 2.3) * d.std(ddof=1) / sqrt(len(d)); out["contrasts"][f"{a} - {b}"] = dict(mean=float(d.mean()), sd=float(d.std(ddof=1)), lo=float(d.mean() - hw), hi=float(d.mean() + hw), pos=int((d > 0).sum()), n=len(d))
    print(f"   {a} - {b}: {d.mean():+.2f} pp SD {d.std(ddof=1):.2f} 95% t [{d.mean()-hw:+.2f}, {d.mean()+hw:+.2f}] pos {(d>0).sum()}/{len(d)}")
json.dump(out, open(f"{W.HERE}/out/headroom_{name}.json", "w"), indent=1)
