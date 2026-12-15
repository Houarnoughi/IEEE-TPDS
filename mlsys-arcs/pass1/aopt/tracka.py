"""Track A runner (resumable per controller/regime/seed). Usage: tracka.py <dev|heldout> <regime> <controller> <dev: cuda id>"""
import sys, os, json, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from aopt import world as W, controllers as C, ppo as R
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); M = json.load(open(f"{H}/manifests/ARCSOPT_PASS1_v1.json"))
def make(name, regime, seed):
    if name == "static_tier": return C.StaticTier()
    if name == "random_feasible": return C.RandomFeasible(seed)
    if name == "greedy_simple": return C.Greedy(estimates="simple")
    if name == "greedy_measured": return C.Greedy()
    if name == "cpsat_1round": return C.CPSAT()
    if name.startswith("planner_H"): return C.Planner(horizon=int(name[9:]))
    if name in ("ppo_long", "ppo_myopic"): return R.PPOController(torch.load(f"{H}/out/ppo/ppo_{regime}_{name[4:]}.pt", weights_only=False)["state"], name=name)
    if name in ("ppo_long_sampled", "ppo_myopic_sampled"): return R.PPOController(torch.load(f"{H}/out/ppo/ppo_{regime}_{name[4:-8]}.pt", weights_only=False)["state"], name=name, sample=True, seed=seed)
    raise ValueError(name)
if __name__ == "__main__":
    stage, regime, name, dev = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]; cfg = M["track_a"].get("cfg_" + regime) or json.load(open(f"{H}/manifests/ARCSOPT_PASS1_v1_addendum_A.json"))["extra_regime"]["cfg"]
    pairs = [(s, s) for s in M["seeds"]["dev_pilot"]] if stage == "dev" else ([(s, s) for s in range(9100, 9112)] if stage == "heldout2" else [tuple(x) for x in M["seeds"]["heldout"]]); split = "dev" if stage == "dev" else "heldout"
    for s, tr in pairs:
        out = f"{H}/out/tracka/{stage}_{regime}_{name}_s{s}.json"
        if os.path.exists(out): continue
        r = W.run_episode(make(name, regime, s), cfg, s, tr, split=split, device=f"cuda:{dev}", keep_log=(stage != "dev")); json.dump(r, open(out, "w"))
    print("done", stage, regime, name)
