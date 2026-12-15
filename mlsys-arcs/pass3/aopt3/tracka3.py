import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world3 as W, controllers3 as C
M = json.load(open(f"{W.HERE}/manifests/ARCSOPT_PASS3_v1.json"))
if __name__ == "__main__":
    regime, dev = sys.argv[1], f"cuda:{sys.argv[2]}"; cfg = M["regimes"][regime]
    for s, tr in [tuple(x) for x in M["seeds"]["heldout"]]:
        for arm in M["track_a"]["arms"]:
            out = f"{W.HERE}/out/tracka/heldout_{regime}_{arm}_s{s}.json"
            if os.path.exists(out): continue
            if arm == "oracle_value": r = W.run_oracle(cfg, s, tr, "heldout", dev, mode="value")
            elif arm == "random_feasible": r = W.run_episode(C.RandomFeasible(s), cfg, s, tr, "heldout", dev)
            else: kind, sig = arm.split("_"); r = W.run_episode((C.Greedy if kind == "greedy" else C.CPSAT)(sig), cfg, s, tr, "heldout", dev)
            json.dump(r, open(out, "w"))
    print("done", regime, flush=True)
