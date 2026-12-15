"""Pass-5 replay runner (per-seed outputs, existing files are skipped). Usage:
  run5.py arms <split> <regime> <gpu> <seed-from> <seed-to> <arm,arm,...>     arms: controllers5.make strings, or random, oracle
  run5.py collect <regime> <gpu> [tag]                                       value-model episodes on dev fitting seeds 300-303 (random) and 304-305 (oracle)
Regimes come from manifests/REGIMES_v1.json; names starting with 'fem_' switch the process to the FEMNIST-digits workload."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world5 as W, controllers5 as C
REG = json.load(open(f"{W.HERE}/manifests/REGIMES_v1.json"))["regimes"]; mode = sys.argv[1]
K = ("auc", "final_acc", "successes", "failures", "bytes", "rounds", "bad_share_of_successes", "distinct_clients", "seed", "pruned", "pruned_bad", "decision_ms_mean")
fn = lambda s: s.replace("+", "-").replace(":", "_").replace("@", "_at_").replace(",", "_")
if mode == "collect":
    reg, dev = sys.argv[2], f"cuda:{sys.argv[3]}"; tag = sys.argv[4] if len(sys.argv) > 4 else ""; out = f"{W.HERE}/out/records{tag}/{reg}.json"; os.makedirs(os.path.dirname(out), exist_ok=True)
    if reg.startswith("fem_"): W.use_femnist()
    if not os.path.exists(out):
        rec = []
        for s in (300, 301, 302, 303): W.run_oracle(REG[reg], s, s, "dev", dev, mode="random", record=rec)
        for s in (304, 305): W.run_oracle(REG[reg], s, s, "dev", dev, mode="value", record=rec)
        json.dump(rec, open(out, "w"))
    print("collect", reg, flush=True)
else:
    split, reg, dev, s0, s1, arms = sys.argv[2], sys.argv[3], f"cuda:{sys.argv[4]}", int(sys.argv[5]), int(sys.argv[6]), sys.argv[7].split(","); O = f"{W.HERE}/out/runs/{split}"; os.makedirs(O, exist_ok=True)
    if reg.startswith("fem_"): W.use_femnist()
    for s in range(s0, s1 + 1):
        for arm in arms:
            out = f"{O}/{reg}__{fn(arm)}__s{s}.json"
            if os.path.exists(out): continue
            if arm == "oracle": r = W.run_oracle(REG[reg], s, s, split, dev, mode="value")
            elif arm == "random": r = W.run_episode(C.RandomFeasible(s), REG[reg], s, s, split, dev)
            else: ctl, extra = C.make(arm); r = W.run_episode(ctl, dict(REG[reg], **extra), s, s, split, dev)
            json.dump({k: r[k] for k in K if k in r}, open(out, "w"))
    print("arms", split, reg, s0, s1, sys.argv[7], flush=True)
