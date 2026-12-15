"""POST HOC: reads the replicate replays of the 16 pass-4 skew episodes (out/diag_skew) and reports where the physical contrast falls in the spread
of the replay contrast when the local mini-batch draws are resampled."""
import json, os, glob, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); P4 = os.path.expanduser("~/mlsys-arcs/pass4/out/phys")
def a(arm, ep, rep): f = f"{H}/out/diag_skew/replay_skew_{arm}_ep{ep}_r{rep}.json"; return json.load(open(f))["auc"] if os.path.exists(f) else None
reps = [r for r in range(1, 9) if all(a(arm, e, r) is not None for arm in ("learned3", "proxy", "lcval-div") for e in range(16))]; out = dict(replicates=reps)
phys = {arm: [json.load(open(f"{P4}/physical_skew_{arm}_ep{e}.json"))["auc"] for e in range(16)] for arm in ("learned3", "proxy", "lcval-div")}; orig = {arm: [json.load(open(f"{P4}/replay_skew_{arm}_ep{e}.json"))["auc"] for e in range(16)] for arm in ("learned3", "proxy", "lcval-div")}
for name, x, y in (("learned3-proxy", "learned3", "proxy"), ("lcval+div-proxy", "lcval-div", "proxy")):
    rc = [100 * float(np.mean([a(x, e, r) - a(y, e, r) for e in range(16)])) for r in reps]; pc = 100 * float(np.mean(np.array(phys[x]) - np.array(phys[y]))); oc = 100 * float(np.mean(np.array(orig[x]) - np.array(orig[y])))
    out[name] = dict(physical=pc, original_replay=oc, replicate_means=rc, rep_min=min(rc), rep_max=max(rc), rep_mean=float(np.mean(rc)), rep_sd=float(np.std(rc, ddof=1)) if len(rc) > 1 else None, physical_inside_range=bool(min(rc) <= pc <= max(rc)))
    print(f"{name}: physical {pc:+.2f} | original replay {oc:+.2f} | {len(rc)} replicate replays: mean {np.mean(rc):+.2f}, SD {out[name]['rep_sd']:.2f}, range [{min(rc):+.2f}, {max(rc):+.2f}] -> physical inside the range: {out[name]['physical_inside_range']}")
for arm in ("learned3", "proxy"):
    lv = [100 * float(np.mean([a(arm, e, r) for e in range(16)])) for r in reps]; print(f"   level {arm}: physical {100*np.mean(phys[arm]):.2f} | original replay {100*np.mean(orig[arm]):.2f} | replicates {np.mean(lv):.2f} (range {min(lv):.2f}-{max(lv):.2f})"); out[f"level_{arm}"] = dict(physical=100 * float(np.mean(phys[arm])), original=100 * float(np.mean(orig[arm])), rep_min=min(lv), rep_max=max(lv))
json.dump(out, open(f"{H}/out/diag_skew.json", "w"), indent=1)
