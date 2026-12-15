"""Pass-6 replay runner (per-seed outputs with the systems log summary and the accuracy curve; existing files are skipped). Usage:
  run6.py arms <split> <regime> <gpu> <seed-from> <seed-to> <arm,arm,...>     arms: controllers6.make strings, or random, oracle
Regimes: manifests/REGIMES_v1.json. Names starting with fem_ switch the process to FEMNIST digits, cifar_ to CIFAR-10 / ResNet-18."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world6 as W, controllers6 as C
from lib6 import fn
REG = json.load(open(f"{W.HERE}/manifests/REGIMES_v1.json"))["regimes"]
REG.update(json.load(open(f"{W.HERE}/manifests/REGIMES_posthoc_cifar10n.json"))["regimes"]); REG.update(json.load(open(f"{W.HERE}/manifests/REGIMES_posthoc_load.json"))["regimes"]); REG.update(json.load(open(f"{W.HERE}/manifests/REGIMES_posthoc_late.json"))["regimes"]); REG.update(json.load(open(f"{W.HERE}/manifests/REGIMES_posthoc_skew.json"))["regimes"])          # post hoc regimes, kept in their own file
K = ("auc", "final_acc", "successes", "failures", "bytes", "rounds", "bad_share_of_successes", "distinct_clients", "seed", "pruned", "pruned_bad", "sys", "curve", "elapsed", "profile_counts", "n_part", "n_fail", "jain", "tiers", "n_samples", "class_acc", "slow_classes")
def js(o): return float(o) if isinstance(o, (np.floating, np.integer)) else o
VERSION = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "VERSION")).read().strip()          # written by make_version.sh: version name and SHA-256 of the code snapshot
if __name__ == "__main__":
    # ARCS_RUNDIR: other output folder for reruns that add fields (the split stays the same)
    # optional 8th argument: mini-batch redraw index (post hoc variance study); outputs then go to out/runs/<split>_redraw<k>/
    split, reg, dev, s0, s1, arms = sys.argv[2], sys.argv[3], f"cuda:{sys.argv[4]}", int(sys.argv[5]), int(sys.argv[6]), sys.argv[7].split(","); RD = int(sys.argv[8]) if len(sys.argv) > 8 else 0; O = f"{W.HERE}/out/runs/" + (os.environ.get("ARCS_RUNDIR") or split) + (f"_redraw{RD}" if RD else ""); os.makedirs(O, exist_ok=True); cfg = dict(REG[reg]); tgt = cfg.pop("target", None)
    if reg.startswith("fem_"): W.use_femnist()
    if reg.startswith("cifar"): W.use_cifar()
    for s in range(s0, s1 + 1):
        for arm in arms:
            out = f"{O}/{reg}__{fn(arm)}__s{s}.json"
            if os.path.exists(out): continue
            if arm == "oracle": r = W.run_oracle(cfg, s, s, split, dev, mode="value")
            elif arm == "random": r = W.run_episode(C.C5.RandomFeasible(s), cfg, s, s, split, dev, tgt, RD)
            else: ctl, extra = C.make(arm, s); r = W.run_episode(ctl, dict(cfg, **extra), s, s, split, dev, tgt, RD)
            o = {k: r[k] for k in K if k in r}; o["runner_version"] = VERSION; json.dump(o, open(out, "w"), default=js)
    print("arms", split, reg, s0, s1, sys.argv[7], flush=True)
