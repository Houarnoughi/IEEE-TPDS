"""Held-out replay runs of the frozen manifest. Usage: heldout4.py <regime> <gpu>"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world4 as W, controllers4 as C
M = json.load(open(f"{W.HERE}/manifests/ARCSOPT_PASS4_v1.json")); REG = json.load(open(f"{W.HERE}/manifests/REGIMES_v2.json"))["regimes"]; reg, dev = sys.argv[1], f"cuda:{sys.argv[2]}"; cfg = REG[reg]; O = f"{W.HERE}/out/heldout"; os.makedirs(O, exist_ok=True)
K = ("auc", "final_acc", "successes", "failures", "bytes", "rounds", "bad_share_of_successes", "distinct_clients", "seed")
for n, (s, tr) in enumerate(M["heldout"]["pairs"]):
    for arm in M["heldout"]["arms"]:
        out = f"{O}/{reg}__{arm.replace('+', '-')}__s{s}.json"
        if os.path.exists(out) or (arm == "oracle_value" and n >= 10): continue
        r = W.run_oracle(cfg, s, tr, "heldout", dev, mode="value") if arm == "oracle_value" else W.run_episode(C.RandomFeasible(s), cfg, s, tr, "heldout", dev) if arm == "random_feasible" else W.run_episode(C.make(arm[7:]), cfg, s, tr, "heldout", dev)
        json.dump({k: r[k] for k in K}, open(out, "w"))
print("done", reg, flush=True)
