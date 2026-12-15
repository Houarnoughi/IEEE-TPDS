import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world2 as W, controllers2 as C
M = json.load(open(f"{W.HERE}/manifests/ARCSOPT_PASS2_v1.json"))
def make(name, seed):
    return {"static_tier": lambda: C.StaticTier(), "random_feasible": lambda: C.RandomFeasible(seed), "greedy_simple": lambda: C.Greedy(estimates="simple"), "greedy_measured": lambda: C.Greedy(), "cpsat_1round": lambda: C.CPSAT()}[name]()
if __name__ == "__main__":
    regime, name, dev = sys.argv[1], sys.argv[2], sys.argv[3]; cfg = M["track_a"]["regimes"][regime]
    for s, tr in [tuple(x) for x in M["seeds"]["heldout"]]:
        out = f"{W.HERE}/out/tracka/heldout_{regime}_{name}_s{s}.json"
        if os.path.exists(out): continue
        json.dump(W.run_episode(make(name, s), cfg, s, tr, split="heldout", device=f"cuda:{dev}", keep_log=True), open(out, "w"))
    print("done", regime, name, flush=True)
