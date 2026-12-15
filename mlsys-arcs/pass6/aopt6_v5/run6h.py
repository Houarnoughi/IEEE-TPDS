"""Hindsight oracle on the held-out pairs that passes 4 and 5 did not cover (they ran it on the first 10 of 20 pairs), with the frozen pass-4 / pass-5
code, so that headroom and recovered shares can be recomputed on all 20 pairs. Usage: run6h.py <4|5> <regime> <gpu>"""
import sys, os, json
H6 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); which, reg, dev = sys.argv[1], sys.argv[2], f"cuda:{sys.argv[3]}"; O = f"{H6}/out/runs/headroom20"; os.makedirs(O, exist_ok=True)
if which == "4":
    sys.path.insert(0, os.path.expanduser("~/mlsys-arcs/pass4/aopt4")); import world4 as W; REG = json.load(open(os.path.expanduser("~/mlsys-arcs/pass4/manifests/REGIMES_v2.json")))["regimes"]; seeds = range(9610, 9620)
else:
    sys.path.insert(0, os.path.expanduser("~/mlsys-arcs/pass5/aopt5")); import world5 as W; REG = json.load(open(os.path.expanduser("~/mlsys-arcs/pass5/manifests/REGIMES_v1.json")))["regimes"]; seeds = range(9810, 9820)
    if reg.startswith("fem_"): W.use_femnist()
for s in seeds:
    out = f"{O}/p{which}__{reg}__oracle__s{s}.json"
    if os.path.exists(out): continue
    r = W.run_oracle(REG[reg], s, s, "heldout", dev, mode="value"); json.dump({k: r[k] for k in ("auc", "final_acc", "successes", "failures", "bytes", "rounds", "bad_share_of_successes", "seed")}, open(out, "w"), default=float)
print("headroom20", which, reg, flush=True)
