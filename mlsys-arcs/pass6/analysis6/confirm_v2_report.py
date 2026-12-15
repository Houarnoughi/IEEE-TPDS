"""Single frozen readout of manifests/ANALYSIS_v2_confirm.md. Refuses to read any result unless all 2,880 expected files exist and are valid
(seed, regime, arm and sealed runner match). Fresh seeds 30000-30239 only; never pooled with the 20 held-out seeds."""
import sys, os, json, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{H}/aopt6_v5"); from lib6 import ci
fn = lambda s: s.replace("+", "-").replace(":", "_"); seeds = range(30000, 30240); NORM = ("ordinary_L0", "ordinary", "ordinary_L20"); SKEW = ("ordinary_tierskew",); BASE = "est:meas:5"; ARMS = dict(primary="est:meas:50:pq1", secondary="est:meas:5:dp4:pq1"); D = f"{H}/out/runs/confirm_v2"; RV = open(f"{H}/aopt6_v5/VERSION").read().strip()
exp = [f"{r}__{fn(a)}__s{s}.json" for r in NORM + SKEW for a in [BASE] + list(ARMS.values()) for s in seeds]; have = set(os.listdir(D)); miss = [f for f in exp if f not in have]; extra = sorted(have - set(exp))
if miss or extra: print(f"NOT READ: {len(miss)} of {len(exp)} expected files missing, {len(extra)} unexpected"); sys.exit(1)
bad = []; R = {}
for f in exp:                                      # validation pass: fields only
    try: j = json.load(open(f"{D}/{f}")); ok = j["seed"] == int(f.split("__s")[1][:-5]) and j.get("runner_version") == RV and len(j["class_acc"]) == 10 and (("tierskew" in f) == bool(j.get("slow_classes")))
    except Exception: ok = False
    if not ok: bad.append(f)
    else: R[f] = j
if bad: print(f"NOT READ: {len(bad)} invalid files, e.g. {bad[:3]}"); sys.exit(1)
def per_seed(a, regs):
    out = []
    for s in seeds:
        v = []
        for r in regs:
            j = R[f"{r}__{fn(a)}__s{s}.json"]; ca = sorted(c for c in j["class_acc"] if c is not None); v.append([100 * j["auc"], 100 * j["final_acc"], 100 * ca[0], 100 * np.mean(ca[:3]), 100 * np.mean([j["class_acc"][k] for k in j["slow_classes"]]) if j.get("slow_classes") else np.nan])
        out.append(np.mean(v, 0))
    return np.array(out)
MET = ("taa", "final", "worst_class", "worst3", "slow_class"); OUT = dict(analysis=open(f"{H}/manifests/ANALYSIS_v2_confirm.sha256").read().split()[0], files=len(exp), seeds=[seeds[0], seeds[-1]], runner=RV, arms={})
for pn, regs, corr in (("correlated", SKEW, True), ("normal", NORM, False)):
    B = per_seed(BASE, regs); C = {}
    for role, a in ARMS.items():
        A = per_seed(a, regs); c = dict(pairs=len(A), arm_mean={m: float(A[:, i].mean()) for i, m in enumerate(MET) if not np.isnan(A[:, i]).any()}, baseline_mean={m: float(B[:, i].mean()) for i, m in enumerate(MET) if not np.isnan(B[:, i]).any()})
        for i, m in enumerate(MET):
            d = A[:, i] - B[:, i]
            if np.isnan(d).any(): c[m] = None; continue
            mean, lo, hi, sd, n, p = ci(d); c[m] = dict(mean=float(mean), lo=float(lo), hi=float(hi), sd=float(sd), p=float(p))
        C[role] = c
    ps = sorted(((C[r]["taa"]["p"], r) for r in C)); C[ps[0][1]]["taa_p_holm"] = min(1.0, 2 * ps[0][0]); C[ps[1][1]]["taa_p_holm"] = max(C[ps[0][1]]["taa_p_holm"], ps[1][0])
    for role, c in C.items():
        pm = c["slow_class"] if corr else c["worst3"]; c["protection"] = ("protects the slow tier" if corr else "protects the worst classes") if pm["lo"] >= -2.0 else "protection not shown"; c["gain"] = "keeps the gain" if c["taa"]["lo"] > 0 else ("loses TAA" if c["taa"]["hi"] < 0 else "gain not shown")
        c["three_level"] = ("protection shown" + (" (small loss shown)" if pm["hi"] < 0 else "")) if pm["lo"] >= -2.0 else ("harm shown" if pm["hi"] < 0 else "inconclusive (interval)"); OUT["arms"].setdefault(role, {})[pn] = c
        f_ = lambda v, k=2: "n/a" if v is None else f"{v['mean']:+.{k}f} [{v['lo']:+.{k}f}, {v['hi']:+.{k}f}]"; print(f"{role:9s} {ARMS[role]:20s} {pn:10s} n={c['pairs']} TAA {f_(c['taa'])} pH={c['taa_p_holm']:.4f} | slow-tier {f_(c['slow_class'], 1)} | worst3 {f_(c['worst3'], 1)} | worst {f_(c['worst_class'], 1)} | final {f_(c['final'], 1)} -> {c['gain']}; {c['protection']}; [{c['three_level']}]")
P_ = OUT["arms"]["primary"]; OUT["confirmed"] = bool(P_["correlated"]["protection"] == "protects the slow tier" and P_["normal"]["gain"] == "keeps the gain"); print("PRIMARY: quota at full strength", "CONFIRMED" if OUT["confirmed"] else "NOT CONFIRMED", "(protects the slow tier in the correlated partition AND keeps the gain in the normal partition)")
json.dump(OUT, open(f"{H}/out/confirm_v2_summary.json", "w"), indent=1)
