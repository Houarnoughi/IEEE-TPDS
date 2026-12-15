"""Step 3 on development seeds 100-109: Greedy with each deployable value signal; share of the oracle headroom recovered relative to the pass-2 proxy."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world3 as W, controllers3 as C
from math import sqrt
REG = json.load(open(f"{W.HERE}/manifests/REGIMES_v1.json"))["regimes"]; name = sys.argv[1]; dev = f"cuda:{sys.argv[2]}"; cfg = REG[name]; SEEDS = range(100, 110); hr = json.load(open(f"{W.HERE}/out/headroom_{name}.json")); orc = np.array(hr["auc"]["oracle_value"]); out = dict(regime=name, auc={}, bad_share={}, recovery={})
for sig in C.SIGNALS:
    rs = [W.run_episode(C.Greedy(sig), cfg, s, s, "dev", dev) for s in SEEDS]; out["auc"][sig] = [r["auc"] for r in rs]; out["bad_share"][sig] = float(np.mean([r["bad_share_of_successes"] for r in rs]))
    print(f"{name:13s} greedy_{sig:8s} AUC {100*np.mean(out['auc'][sig]):.2f} (SD {100*np.std(out['auc'][sig], ddof=1):.2f}) succ {np.mean([r['successes'] for r in rs]):.0f} fail {np.mean([r['failures'] for r in rs]):.1f} bad-share {out['bad_share'][sig]:.2f} distinct {np.mean([r['distinct_clients'] for r in rs]):.1f}", flush=True)
px = np.array(out["auc"]["proxy"]); head = 100 * (orc - px).mean()
for sig in C.SIGNALS[1:]:
    d = 100 * (np.array(out["auc"][sig]) - px); hw = 2.262 * d.std(ddof=1) / sqrt(len(d)); out["recovery"][sig] = dict(gain=float(d.mean()), lo=float(d.mean() - hw), hi=float(d.mean() + hw), pos=int((d > 0).sum()), share_of_headroom=float(d.mean() / head))
    print(f"   {sig} - proxy: {d.mean():+.2f} pp [{d.mean()-hw:+.2f}, {d.mean()+hw:+.2f}] pos {(d>0).sum()}/10 = {100*d.mean()/head:.0f}% of the {head:.2f} pp oracle headroom")
json.dump(out, open(f"{W.HERE}/out/signals_dev_{name}.json", "w"), indent=1)
