"""POST HOC estimator study, held-out analysis. Usage: est_report.py <cnn|resnet>
Per load level (0, 1, 2 x the assumed load): every estimator at the fixed 5% margin and at its margin tuned on development seeds
(manifests/EST_v1_<wl>.json): TAA, miss rate, participation coverage (clients ever selected, Gini of the selection counts);
contrasts against the nominal estimator, the measured estimator and the best online baseline (chosen on development TAA), paired 95% t
intervals over 20 pairs, Holm over the estimators per load; observation-realism variants of the measured estimator and the share of its gain
over the best online baseline that survives. Writes out/est_summary_<wl>.json."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "aopt6_v3")); from lib6 import *
wl = sys.argv[1]; M = json.load(open(f"{H}/manifests/EST_v1_{wl}.json")); ch = M["development"]["online_options"]; tuned = {k: int(v) for k, v in M["tuned_margin"].items()}; KINDS = ("nom", "bench", "prof", "meas", "ewma", "pewma", "pp90")
arm = lambda k, m: f"est:{k}:{m}" + (":" + ch[k]["options"] if k in ch else ""); seeds = range(9800, 9820) if wl == "cnn" else range(10200, 10220); base = "ordinary" if wl == "cnn" else "cifarp_ordinary"
V2 = {}; EDGE = {}; LAB = {}
if os.path.exists(f"{H}/manifests/EST_v2_{wl}.json"): _m2 = json.load(open(f"{H}/manifests/EST_v2_{wl}.json")); V2 = dict(_m2["chosen"]); EDGE = dict(_m2["at_grid_edge"]); LAB = {k: v.split(":", 3)[-1] for k, v in V2.items()}
dev = {k: M["development"]["table"][k][str(tuned[k])]["mean"] for k in KINDS}; best_online = max(("ewma", "pewma", "pp90"), key=lambda k: dev[k]); OUT = dict(tuned_margin=tuned, best_online=best_online, online_options=ch)
def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x); return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum())) if x.sum() > 0 else 0.0
META = json.load(open(f"{H}/out/client_meta_{wl}.json")) if os.path.exists(f"{H}/out/client_meta_{wl}.json") else {}; TIERS = ("ws_gpu", "ws_cpu", "pi5", "pi4", "pi3")
def get(reg, a):
    fs = [f"{H}/out/runs/heldout/{reg}__{fn(a)}__s{s}.json" for s in seeds]
    if not all(os.path.exists(f) for f in fs): return None
    J = [json.load(open(f)) for f in fs]; sel = [np.array(j["n_part"]) + np.array(j["n_fail"]) for j in J if "n_part" in j]; fc = [f"{H}/out/runs/heldout_ca/{reg}__{fn(a)}__s{s}.json" for s in seeds]
    JC = J if all("class_acc" in j for j in J) else ([json.load(open(f)) for f in fc] if all(os.path.exists(f) for f in fc) else None)          # per-class accuracy: from the run itself or from its rerun in heldout_ca
    worst = float(np.mean([100 * min(c for c in j["class_acc"] if c is not None) for j in JC])) if JC else None; ts = {t: [] for t in TIERS}; never_c = []; never_d = []
    for s_, j in zip(seeds, J):
        if "n_part" not in j: continue
        tiers = j.get("tiers") or META.get(str(s_), {}).get("tiers"); n = j.get("n_samples") or META.get(str(s_), {}).get("n"); x = np.array(j["n_part"]) + np.array(j["n_fail"])
        if tiers is None: continue
        for t in TIERS: ts[t].append(100 * x[[k for k, tt in enumerate(tiers) if tt == t]].sum() / max(x.sum(), 1))
        never_c.append(100 * float((x == 0).mean())); never_d.append(100 * float(np.array(n)[x == 0].sum() / np.sum(n)))
    return dict(worst=worst, final=float(np.mean([100 * j["final_acc"] for j in J])), round_p95=float(np.mean([j["sys"]["round_s_p95"] for j in J])), tier_share={t: float(np.mean(v)) for t, v in ts.items() if v}, never_clients=float(np.mean(never_c)) if never_c else None, never_data=float(np.mean(never_d)) if never_d else None, taa=np.array([100 * j["auc"] for j in J]), miss=100 * sum(j["sys"]["late"] for j in J) / sum(j["sys"]["attempts"] for j in J), rounds=float(np.mean([j["rounds"] for j in J])), covered=float(np.mean([(s > 0).sum() for s in sel])) if sel else None, nclients=int(len(sel[0])) if sel else None, gini=float(np.mean([gini(s) for s in sel])) if sel else None, round_s=float(np.mean([j["sys"]["round_s_median"] for j in J])))
print(f"{wl}: tuned margins {tuned}; best online baseline on development seeds: {best_online}; online options {ch}")
for sc, suf in ((0, "_L0"), (1, ""), (2, "_L20")):
    reg = base + suf; R = {}
    for k in KINDS:
        for tag, m in (("fixed", 5), ("tuned", tuned[k])):
            r = get(reg, arm(k, m))
            if r: R[(k, tag)] = r
    for k in V2:                                   # speed-filter / duration-penalty arms at their tuned setting (EST_v2)
        r = get(reg, V2[k])
        if r: R[(k, "tuned")] = r
    if not R: print(f"=== load x{sc}: no runs"); continue
    print(f"=== load x{sc} ({reg})"); 
    for (k, tag), r in R.items():
        OUT[f"L{sc}|{k}|{tag}"] = dict(margin=(5 if tag == "fixed" else tuned[k]) if k in tuned else None, at_grid_edge=bool(tag == "tuned" and (EDGE.get(k) if k in EDGE else tuned.get(k) == 50)), taa=float(r["taa"].mean()), miss=r["miss"], rounds=r["rounds"], covered=r["covered"], nclients=r["nclients"], gini=r["gini"], round_s=r["round_s"], round_p95=r["round_p95"], final=r["final"], worst_class=r["worst"], tier_share=r["tier_share"], never_clients=r["never_clients"], never_data=r["never_data"], arm=LAB.get(k))
        o = OUT[f"L{sc}|{k}|{tag}"]; print(f"   {k:8s} {tag:5s} {('margin %2d%%' % o['margin']) if o['margin'] is not None else LAB[k]:14s}{' EDGE' if o['at_grid_edge'] else '     '} | TAA {o['taa']:6.2f} final {o['final']:5.1f} worst class {(o['worst_class'] if o['worst_class'] is not None else float('nan')):5.1f} | miss {o['miss']:5.1f}% | rounds {o['rounds']:5.1f}, round s median {o['round_s']:.2f} p95 {o['round_p95']:.2f} | tier shares % " + " ".join(f"{t}:{o['tier_share'].get(t, 0):.0f}" for t in TIERS) + f" | never selected: {o['never_clients']:.0f}% of clients, {o['never_data']:.0f}% of data | Gini {o['gini']:.2f}")
    for tag in ("fixed", "tuned"):
        ps = []; ks = []
        for k in KINDS:
            for ref in ("nom", "meas", best_online):
                if (k, tag) in R and (ref, tag) in R and k != ref:
                    d = R[(k, tag)]["taa"] - R[(ref, tag)]["taa"]; m, lo, hi, sd, n, p = ci(d); OUT[f"L{sc}|{k}-{ref}|{tag}"] = dict(mean=float(m), lo=float(lo), hi=float(hi), n=int(n), p=float(p))
                    if ref == "meas": ps.append(p); ks.append(f"L{sc}|{k}-{ref}|{tag}")
        if ps:
            for kk, a in zip(ks, holm(ps)): OUT[kk]["holm_p"] = float(a)
        if ("meas", tag) in R: print(f"   [{tag}] measured minus: " + " | ".join(f"{k} {OUT[f'L{sc}|meas-{k}|{tag}']['mean']:+.2f} [{OUT[f'L{sc}|meas-{k}|{tag}']['lo']:+.2f},{OUT[f'L{sc}|meas-{k}|{tag}']['hi']:+.2f}]" for k in ("nom", best_online) if f"L{sc}|meas-{k}|{tag}" in OUT) + " | " + " | ".join(f"{k} {-OUT[f'L{sc}|{k}-meas|{tag}']['mean']:+.2f} (Holm p {OUT[f'L{sc}|{k}-meas|{tag}']['holm_p']:.3f})" for k in KINDS if f"L{sc}|{k}-meas|{tag}" in OUT))
    for k in V2:
        if (k, "tuned") not in R: continue
        for ref in KINDS:
            if (ref, "tuned") in R: d = R[(k, "tuned")]["taa"] - R[(ref, "tuned")]["taa"]; m, lo, hi, sd, n, p = ci(d); OUT[f"L{sc}|{k}-{ref}|tuned"] = dict(mean=float(m), lo=float(lo), hi=float(hi), n=int(n), p=float(p))
        print(f"   {k} ({LAB[k]}) minus tuned: " + " | ".join(f"{ref} {OUT[f'L{sc}|{k}-{ref}|tuned']['mean']:+.2f} [{OUT[f'L{sc}|{k}-{ref}|tuned']['lo']:+.2f},{OUT[f'L{sc}|{k}-{ref}|tuned']['hi']:+.2f}]" for ref in KINDS if f"L{sc}|{k}-{ref}|tuned" in OUT))
    for k in KINDS:
        if (k, "fixed") in R and (k, "tuned") in R and tuned[k] != 5: d = R[(k, "tuned")]["taa"] - R[(k, "fixed")]["taa"]; m, lo, hi, sd, n, p = ci(d); OUT[f"L{sc}|{k}|tuned-fixed"] = dict(mean=float(m), lo=float(lo), hi=float(hi)); print(f"   {k}: tuned margin minus 5% {fmt(d)}")
    # observation realism of the measured estimator (tuned margin)
    mt = tuned["meas"]; ref = R.get(("meas", "tuned")); on = R.get((best_online, "tuned"))
    if ref and on and sc > 0:
        g0 = (ref["taa"] - on["taa"]).mean(); print(f"   observation realism (measured at {mt}%): gain over the best online baseline with exact observation {g0:+.2f}")
        for v, lab in ((f"est:meas:{mt}:lag1", "lag1"), (f"est:meas:{mt}:noise0.1", "noise0.1"), (f"est:meas:{mt}:noise0.2", "noise0.2"), (f"est:meas:{mt}:noise0.4", "noise0.4")):
            r = get(reg, v)
            if r: d = r["taa"] - on["taa"]; m, lo, hi, sd, n, p = ci(d); d2 = r["taa"] - ref["taa"]; c2 = ci(d2); OUT[f"L{sc}|real|{lab}"] = dict(vs_online=dict(mean=float(m), lo=float(lo), hi=float(hi)), vs_exact=dict(mean=float(c2[0]), lo=float(c2[1]), hi=float(c2[2])), miss=r["miss"], survives_pct=float(100 * m / g0) if abs(g0) > 1e-9 else None); print(f"      {lab:9s} minus exact {fmt(d2)} | minus best online {fmt(d)} | miss {r['miss']:.1f}%" + (f" | share of the gain surviving {100 * m / g0:.0f}%" if g0 > 0.05 else ""))
        rm = get(reg, f"est:meas:{mt}@mid"); om = get(reg, arm(best_online, tuned[best_online]) + "@mid")
        if rm and om: d = rm["taa"] - om["taa"]; m, lo, hi, sd, n, p = ci(d); OUT[f"L{sc}|real|mid"] = dict(vs_online=dict(mean=float(m), lo=float(lo), hi=float(hi)), miss=rm["miss"], miss_online=om["miss"], survives_pct=float(100 * m / g0) if abs(g0) > 1e-9 else None); print(f"      mid-round load change (both arms in the changed world): measured minus best online {fmt(d)} | miss {rm['miss']:.1f}% vs {om['miss']:.1f}%")
json.dump(OUT, open(f"{H}/out/est_summary_{wl}.json", "w"), indent=1)
