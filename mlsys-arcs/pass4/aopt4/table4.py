"""Development table: headroom and gain of each signal arm over the proxy, per regime. Usage: table4.py [arm ...]"""
import sys, os, json, glob, numpy as np
from math import sqrt
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); REG = list(json.load(open(f"{H}/manifests/REGIMES_v2.json"))["regimes"]); arms = sys.argv[1:] or sorted({os.path.basename(f).split("__greedy_")[1][:-5] for f in glob.glob(f"{H}/out/dev/*__greedy_*.json")} - {"proxy"})
L = lambda r, a: {x["seed"]: x for x in json.load(open(f"{H}/out/dev/{r}__{a}.json"))} if os.path.exists(f"{H}/out/dev/{r}__{a}.json") else None
def ci(d): d = np.asarray(d); hw = 2.262 * d.std(ddof=1) / sqrt(len(d)); return d.mean(), d.mean() - hw, d.mean() + hw
tot = {a: [] for a in arms}
for r in REG:
    px, orc, rnd = L(r, "greedy_proxy"), L(r, "oracle_value"), L(r, "random_feasible")
    if not px: continue
    s = f"{r:16s} proxy {100*np.mean([v['auc'] for v in px.values()]):5.1f} bad {np.mean([v['bad_share_of_successes'] for v in px.values()]):.2f}"
    if orc: m, lo, hi = ci([100 * (orc[k]["auc"] - px[k]["auc"]) for k in px]); s += f" | headroom {m:+5.2f} [{lo:+.1f},{hi:+.1f}]"; head = m
    if rnd: s += f" | prx-rnd {np.mean([100 * (px[k]['auc'] - rnd[k]['auc']) for k in px]):+5.2f}"
    for a in arms:
        x = L(r, "greedy_" + a)
        if x: m, lo, hi = ci([100 * (x[k]["auc"] - px[k]["auc"]) for k in px]); tot[a].append(m); s += f" | {a} {m:+5.2f} [{lo:+.1f},{hi:+.1f}] b{np.mean([v['bad_share_of_successes'] for v in x.values()]):.2f}"
    print(s)
print("mean gain over regimes:", {a: (round(float(np.mean(v)), 2), len(v), "min %.2f" % min(v)) for a, v in tot.items() if v})
