"""Held-out report under manifests/ANALYSIS_v1_heldout.md (frozen before any readout). Usage: heldout_v1_report.py <cnn|resnet> [--allow-partial]"""
import sys, os, json, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{H}/aopt6_v5"); from lib6 import ci
wl = sys.argv[1]; PART = "--allow-partial" in sys.argv; fn = lambda s: s.replace("+", "-").replace(":", "_").replace("@", "_at_").replace(",", "_"); S = json.load(open(f"{H}/manifests/SELECT_v1_{wl}.json"))
NORM, SKEW, seeds = ((("ordinary_L0", "ordinary", "ordinary_L20"), ("ordinary_tierskew",), range(9800, 9820)) if wl == "cnn" else (("cifarp_ordinary",), ("cifarp_tierskew",), range(10200, 10220))); BASE = "est:meas:5"
def one(a, r, s):
    f = next((x for x in (f"{H}/out/runs/heldout_v5/{r}__{fn(a)}__s{s}.json", f"{H}/out/runs/heldout_v5b/{r}__{fn(a)}__s{s}.json") if os.path.exists(x)), None)
    if f is None: return None
    j = json.load(open(f)); x = np.array(j["n_part"]) + np.array(j["n_fail"]); n = np.array(j["n_samples"], float); ca = sorted(c for c in j["class_acc"] if c is not None); p3 = [k for k, t in enumerate(j["tiers"]) if t == "pi3"]
    return np.array([100 * j["auc"], 100 * j["final_acc"], 100 * ca[0], 100 * np.mean(ca[:3]), 100 * np.mean([j["class_acc"][k] for k in j["slow_classes"]]) if j.get("slow_classes") else np.nan, 100 * x[p3].sum() / max(x.sum(), 1), 100 * n[x == 0].sum() / n.sum()])
def per_seed(a, regs):                             # seed -> metrics averaged over the regimes of the partition (only seeds complete in all regimes)
    out = {}
    for s in seeds:
        v = [one(a, r, s) for r in regs]
        if all(x is not None for x in v): out[s] = np.mean(v, 0)
    return out
def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); m = 0.0
    for k, i in enumerate(o): m = max(m, min(1.0, (len(ps) - k) * ps[i])); adj[i] = m
    return adj
MET = ("taa", "final", "worst_class", "worst3", "slow_class")
def contrast(a, b, regs):
    A, B = per_seed(a, regs), per_seed(b, regs); ss = [s for s in seeds if s in A and s in B]
    if len(ss) < 2 or (len(ss) < len(seeds) and not PART): return None
    r = dict(pairs=len(ss), arm_mean={m: float(np.mean([A[s][i] for s in ss])) for i, m in enumerate(MET)}, slow_tier_job_share=float(np.mean([A[s][5] for s in ss])), data_never_selected=float(np.mean([A[s][6] for s in ss])))
    for i, m in enumerate(MET):
        d = np.array([A[s][i] - B[s][i] for s in ss])
        if np.isnan(d).any(): r[m] = None; continue
        mean, lo, hi, sd, n, p = ci(d); r[m] = dict(mean=float(mean), lo=float(lo), hi=float(hi), p=float(p))
    return r
def verdicts(c, corr):
    pm = c["slow_class"] if corr else c["worst3"]; t = c["taa"]; c["protection"] = ("protects the slow tier" if corr else "protects the worst classes") if pm["lo"] >= -2.0 else "protection not shown"
    c["gain"] = "keeps the gain" if (t["lo"] > 0 and c["taa_p_holm"] < 0.05) else ("loses TAA" if t["hi"] < 0 else "gain not shown"); c["helps_1pt_rule"] = bool(t["mean"] >= 1.0 and t["lo"] > 0)
OUT = dict(analysis="manifests/ANALYSIS_v1_heldout.md " + open(f"{H}/manifests/ANALYSIS_v1_heldout.sha256").read().split()[0], select=open(f"{H}/manifests/SELECT_v1_{wl}.sha256").read().split()[0], baseline=BASE, families={}, incomplete=[])
fmt = lambda v: "n/a" if v is None else f"{v['mean']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]"
for fam, v in S["selected"].items():
    arms = [(k, a) for k, a in (("constrained", v["constrained"]), ("unconstrained", v["unconstrained"])) if a and a != BASE]; arms = [(k, a) for i, (k, a) in enumerate(arms) if a not in [x[1] for x in arms[:i]]]; OUT["families"][fam] = {}
    for pname, regs, corr in (("normal", NORM, False), ("correlated", SKEW, True)):
        C = [(k, a, contrast(a, BASE, regs)) for k, a in arms]; miss = [a for k, a, c in C if c is None]; OUT["incomplete"] += [f"{fam}|{pname}|{a}" for a in miss]; C = [x for x in C if x[2] is not None]
        if not C: continue
        ph = holm([c["taa"]["p"] for _, _, c in C])
        for (k, a, c), p_ in zip(C, ph):
            c["taa_p_holm"] = float(p_); c["choice"] = k if v["constrained"] != v["unconstrained"] else "constrained = unconstrained"; verdicts(c, corr); OUT["families"][fam].setdefault(a, {})[pname] = c
            print(f"{wl} {fam:14s} {a.split(':', 1)[1]:18s} {c['choice'][:13]:13s} {pname:10s} n={c['pairs']} TAA {fmt(c['taa'])} pH={p_:.3f} | final {fmt(c['final'])} | worst {fmt(c['worst_class'])} | worst3 {fmt(c['worst3'])} | slow {fmt(c['slow_class'])} | pi3 jobs {c['slow_tier_job_share']:.0f}% unused data {c['data_never_selected']:.0f}% -> {c['gain']}; {c['protection']}")
    for a in OUT["families"][fam]:
        c = OUT["families"][fam][a]; c["candidate_rule"] = bool("normal" in c and "correlated" in c and c["normal"]["gain"] == "keeps the gain" and c["correlated"]["protection"] == "protects the slow tier")
if wl == "cnn":
    OUT["quota_curve"] = {}; OUT["fixed_margin"] = {}; OUT["per_load"] = {}
    for base, pre in (("margin50", "est:meas:50:pq"), ("dp4", "est:meas:5:dp4:pq")):
        for rho in ("0.25", "0.5", "1"):
            for pname, regs in (("normal", NORM), ("correlated", SKEW)):
                c = contrast(pre + rho, BASE, regs)
                if c is None: OUT["incomplete"].append(f"quota|{base}|{rho}|{pname}"); continue
                c["label"] = "primary (selected)" if rho == "0.5" else "not selected; descriptive"; OUT["quota_curve"][f"{base}|{rho}|{pname}"] = c; print(f"quota {base:8s} rho {rho:4s} {pname:10s} TAA {fmt(c['taa'])} | final {fmt(c['final'])} | worst {fmt(c['worst_class'])} | worst3 {fmt(c['worst3'])} | slow {fmt(c['slow_class'])} | pi3 jobs {c['slow_tier_job_share']:.0f}%")
    opt = {"ewma": ":a0.7", "pewma": ":a0.7", "pp90": ":q0.75"}
    for m in (5, 10):
        for r in NORM:
            ks = ("nom", "bench", "prof", "ewma", "pewma", "pp90"); C = [(k, contrast(f"est:meas:{m}", f"est:{k}:{m}{opt.get(k, '')}", (r,))) for k in ks]; OUT["incomplete"] += [f"fixed|{m}|{r}|{k}" for k, c in C if c is None]; C = [x for x in C if x[1] is not None]
            if not C: continue
            ph = holm([c["taa"]["p"] for _, c in C])
            for (k, c), p_ in zip(C, ph): c["taa_p_holm"] = float(p_); c["label"] = "fixed margin, no selection"; OUT["fixed_margin"][f"{m}|{r}|{k}"] = c
            print(f"fixed margin {m:2d}% {r:12s} measured minus: " + " | ".join(f"{k} {fmt(c['taa'])} pH={c['taa_p_holm']:.3f}" for k, c in C) + f" || measured: TAA {C[0][1]['arm_mean']['taa']:.2f} final {C[0][1]['arm_mean']['final']:.2f} worst {C[0][1]['arm_mean']['worst_class']:.1f}")
    for fam, v in S["selected"].items():               # secondary: per load level
        for a in dict.fromkeys(x for x in (v["constrained"], v["unconstrained"]) if x and x != BASE):
            for r in NORM:
                c = contrast(a, BASE, (r,))
                if c is not None: OUT["per_load"][f"{a}|{r}"] = c
json.dump(OUT, open(f"{H}/out/select_heldout_{wl}.json", "w"), indent=1); print("incomplete:", len(OUT["incomplete"]), OUT["incomplete"][:6]); print("candidate rules:", [a for f in OUT["families"].values() for a, c in f.items() if c.get("candidate_rule")])
