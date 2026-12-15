"""Development table (dev seeds 100-109): gain of each arm over the proxy per regime. Usage: devtable5.py [regime-prefix]"""
import sys, os, glob, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib5 import *
REG = list(json.load(open(f"{H}/manifests/REGIMES_v1.json"))["regimes"]); S = range(100, 110); pre = sys.argv[1] if len(sys.argv) > 1 else ""; tot = {}
for r in REG:
    if pre and not r.startswith(pre): continue
    arms = sorted({os.path.basename(f).split("__")[1] for f in glob.glob(f"{H}/out/runs/dev/{r}__*__s100.json")} - {"proxy"})
    px = load("dev", r, "proxy", S)
    if not px: continue
    line = f"{r:16s} proxy {100*np.mean(list(px.values())):5.1f}"
    for a in arms:
        d = diff("dev", r, a, "proxy", S)
        if len(d) == 10: line += f" | {a} {d.mean():+5.2f}"; tot.setdefault(a, {})[r] = d.mean()
    print(line)
P4 = REG[:10]; print("\nmean over the ten pass-4 regimes:", {a: (round(float(np.mean([v[r] for r in P4])), 2), "worst %.2f" % min(v[r] for r in P4)) for a, v in tot.items() if all(r in v for r in P4)})
