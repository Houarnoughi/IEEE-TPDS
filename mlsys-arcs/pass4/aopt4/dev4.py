"""Development runs (dev seeds only). Usage:
  dev4.py collect <regime> <gpu> [policy-arm]   value-model episodes: seeds 300-303 random selection, 304-305 oracle selection (validation);
                                                with a policy arm: seeds 306-309 selected by that Greedy arm (second fitting round)
  dev4.py headroom <regime> <gpu>               greedy proxy, random-feasible, oracle on dev seeds 100-109
  dev4.py arms <regime> <gpu> <arm,arm,...>     Greedy with each signal arm on dev seeds 100-109"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world4 as W, controllers4 as C
REG = json.load(open(f"{W.HERE}/manifests/REGIMES_v2.json"))["regimes"]; mode, reg, dev = sys.argv[1], sys.argv[2], f"cuda:{sys.argv[3]}"; cfg = REG[reg]; SEEDS = range(100, 110); O = f"{W.HERE}/out/dev"; os.makedirs(O, exist_ok=True)
def keep(r): return {k: r[k] for k in ("auc", "final_acc", "successes", "failures", "bytes", "rounds", "bad_share_of_successes", "distinct_clients", "seed")}
if mode == "collect":
    pol = sys.argv[4] if len(sys.argv) > 4 else None; out = f"{W.HERE}/out/records/{reg}{'_' + pol.replace('+', '-') if pol else ''}.json"; os.makedirs(os.path.dirname(out), exist_ok=True); rec = []
    if not os.path.exists(out):
        if pol:
            for s in (306, 307, 308, 309): W.run_oracle(cfg, s, s, "dev", dev, mode="policy", record=rec, policy=C.make(pol))
        else:
            for s in (300, 301, 302, 303): W.run_oracle(cfg, s, s, "dev", dev, mode="random", record=rec)
            for s in (304, 305): W.run_oracle(cfg, s, s, "dev", dev, mode="value", record=rec)
        json.dump(rec, open(out, "w"))
    print("collect", reg, pol, len(rec), flush=True)
elif mode == "headroom":
    for arm, fn in (("greedy_proxy", lambda s: W.run_episode(C.Greedy("proxy"), cfg, s, s, "dev", dev)), ("random_feasible", lambda s: W.run_oracle(cfg, s, s, "dev", dev, mode="random")), ("oracle_value", lambda s: W.run_oracle(cfg, s, s, "dev", dev, mode="value"))):
        out = f"{O}/{reg}__{arm}.json"
        if not os.path.exists(out): json.dump([keep(fn(s)) for s in SEEDS], open(out, "w"))
    print("headroom", reg, flush=True)
else:
    for arm in sys.argv[4].split(","):
        out = f"{O}/{reg}__greedy_{arm}.json"
        if not os.path.exists(out): json.dump([keep(W.run_episode(C.make(arm), cfg, s, s, "dev", dev)) for s in SEEDS], open(out, "w"))
    print("arms", reg, sys.argv[4], flush=True)
