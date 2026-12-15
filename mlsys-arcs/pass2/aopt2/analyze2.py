import json, os, sys, glob, numpy as np
from math import sqrt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import search2 as S, world2 as W
H = W.HERE; M = json.load(open(f"{H}/manifests/ARCSOPT_PASS2_v1.json")); HELD = [x[0] for x in M["seeds"]["heldout"]]
TQ = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 19: 2.093}
def line(label, d, unit="pp"):
    d = np.asarray(d, float); n = len(d); sd = d.std(ddof=1); hw = TQ.get(n - 1, 2.1) * sd / sqrt(n); print(f"  {label:70s} {d.mean():+7.2f} {unit} SD {sd:5.2f} 95% t [{d.mean()-hw:+6.2f}, {d.mean()+hw:+6.2f}] pos {int((d>0).sum())}/{n}")
def at(curve, key, lim):
    a = curve[0][2]
    for t, b, acc in curve[1:]:
        if (t if key == "t" else b) > lim: break
        a = acc
    return a
for reg in M["track_a"]["regimes"]:
    R = {}
    for c in M["track_a"]["controllers"]:
        rs = {s: json.load(open(f)) for s in HELD for f in [f"{H}/out/tracka/heldout_{reg}_{c}_s{s}.json"] if os.path.exists(f)}
        if rs: R[c] = rs
    if not R: continue
    cfg = M["track_a"]["regimes"][reg]; print(f"\n=== Track A, {reg}, held-out (test split, {len(HELD)} pairs)\n  controller        runs  AUC% (SD)    final%  acc@half-time  MB     s   rounds succ  fail  empty  repairs  t_target [unreached]  decision ms mean/max")
    for c, rs in R.items():
        v = list(rs.values()); g = lambda k: np.mean([r[k] for r in v]); tt = [r["t_target"] for r in v if r["t_target"] is not None]
        print(f"  {c:16s} {len(v):4d}  {100*g('auc'):5.2f} ({100*np.std([r['auc'] for r in v], ddof=1):4.2f})  {100*g('final_acc'):5.1f}   {100*np.mean([at(r['curve'], 't', cfg['time_budget_s']/2) for r in v]):5.1f}       {g('bytes')/1e6:5.1f} {g('elapsed'):5.0f} {g('rounds'):5.0f} {g('successes'):5.0f} {g('failures'):5.1f} {g('no_contributor_rounds'):5.1f}   {g('repairs'):5.1f}   {np.mean(tt) if tt else float('nan'):6.1f} [{len(v)-len(tt)}]   {g('decision_ms_mean'):7.2f}/{np.max([r['decision_ms_max'] for r in v]):7.1f}")
    if "cpsat_1round" in R: st = [r["solver"] for r in R["cpsat_1round"].values()]; print(f"  cpsat solver: solves {sum(s['solves'] for s in st)}, optimal {sum(s['optimal'] for s in st)}, feasible-only {sum(s['feasible_only'] for s in st)}, fallbacks {sum(s['fallbacks'] for s in st)}, max gap {max(s['max_gap'] for s in st):.4f}")
    d = lambda a, b, key="auc", sc=100: np.array([sc * (R[a][s][key] - R[b][s][key]) for s in HELD if s in R[a] and s in R[b]])
    print("  paired contrasts:"); line("1 profiling: greedy_measured - greedy_simple (AUC)", d("greedy_measured", "greedy_simple")); line("2 search: cpsat_1round - greedy_measured (AUC)", d("cpsat_1round", "greedy_measured"))
    line("  search: cpsat_1round - greedy_measured (final accuracy)", d("cpsat_1round", "greedy_measured", "final_acc")); line("  failures: greedy_measured - greedy_simple", d("greedy_measured", "greedy_simple", "failures", 1), ""); line("  greedy_measured - static_tier (AUC)", d("greedy_measured", "static_tier")); line("  greedy_measured - random_feasible (AUC)", d("greedy_measured", "random_feasible"))
runs = [json.load(open(f)) for f in sorted(glob.glob(f"{H}/out/trackb/search_*.json"))]; allm = M["track_b"]["methods"]["primary"] + M["track_b"]["methods"]["cross_checks"]
if runs:
    print(f"\n=== Track B: search efficiency on the development bundle ({len(runs)} optimizer runs; hypervolume, reference AUC 0.50 / 40 MB)")
    for m in allm:
        rs = [r for r in runs if r["method"] == m]
        if rs: hv = np.array([r["hv_curve"] for r in rs]); print(f"  {m:15s} runs {len(rs)}: " + "  ".join(f"n={n}: {hv[:, n-1].mean():.4f} ({hv[:, n-1].std(ddof=1):.4f})" for n in (12, 24, 36, 48)) + f" | wall {np.mean([r['wall_s'] for r in rs])/60:.1f} min, overhead {np.mean([r['optimizer_overhead_s'] for r in rs]):.0f} s, FL runs {np.mean([r['fl_runs'] for r in rs]):.0f}, duplicates {np.mean([r['cache_hits'] for r in rs]):.1f}")
    get = lambda m, o, n: next((r["hv_curve"][n - 1] for r in runs if r["method"] == m and r["optimizer_seed"] == o), None); seeds = sorted({r["optimizer_seed"] for r in runs})
    for n in (24, 36, 48):
        for m in ("qlognehvi", "nsga2_pymoo", "mopso"):
            ss = [o for o in seeds if get(m, o, n) is not None and get("random", o, n) is not None]
            if len(ss) > 2: line(f"HV@{n}: {m} - random (paired by optimizer seed)", [100 * (get(m, o, n) - get("random", o, n)) for o in ss], "x0.01")
    for a, b in (("qlognehvi", "parego_scratch"), ("nsga2_pymoo", "nsga2_scratch"), ("qlognehvi", "nsga2_pymoo"), ("qlognehvi", "mopso")):
        ss = [o for o in seeds if get(a, o, 48) is not None and get(b, o, 48) is not None]
        if len(ss) > 2: line(f"HV@48: {a} - {b}", [100 * (get(a, o, 48) - get(b, o, 48)) for o in ss], "x0.01")
    allp = np.array([[h["auc"], h["bytes"] / 1e6] for r in runs for h in r["history"]]); print(f"  objective ranges over {len(allp)} evaluations: AUC {allp[:,0].min():.3f}-{allp[:,0].max():.3f}, bytes {allp[:,1].min():.1f}-{allp[:,1].max():.1f} MB; corr {np.corrcoef(allp[:,0], allp[:,1])[0,1]:+.2f}")
p = f"{H}/out/trackb/heldout_finalists.json"
if os.path.exists(p):
    hf = json.load(open(p)); a = hf["anchor_heldout"]; ad = hf["anchor_dev"]; print(f"\n=== Track B: held-out finalists (test split, 20 pairs). Anchor: dev AUC {100*ad['auc']:.2f} / {ad['bytes']/1e6:.2f} MB; held-out AUC {100*a['auc']:.2f} / {a['bytes']/1e6:.2f} MB")
    V = {}
    for m in allm:
        rs = sorted([r for r in hf["runs"] if r["method"] == m], key=lambda r: r["optimizer_seed"])
        if not rs: continue
        f1 = [r["finalists"]["best_auc_within_anchor_bytes"] for r in rs]; f2 = [r["finalists"]["fewest_bytes_at_anchor_auc"] for r in rs]
        V[m] = dict(seeds=[r["optimizer_seed"] for r in rs], f1_auc=np.array([100 * f["heldout"]["auc"] for f in f1]), f1_bytes=np.array([f["heldout"]["bytes"] / 1e6 for f in f1]), f2_auc=np.array([100 * f["heldout"]["auc"] for f in f2]), f2_bytes=np.array([f["heldout"]["bytes"] / 1e6 for f in f2]))
        print(f"  {m:15s} F1 best AUC within anchor bytes: held-out AUC {V[m]['f1_auc'].mean():.2f} (SD {V[m]['f1_auc'].std(ddof=1):.2f}), bytes {V[m]['f1_bytes'].mean():.2f} MB; within the anchor's held-out bytes in {int((V[m]['f1_bytes'] <= a['bytes']/1e6).sum())}/{len(rs)}; anchor fallback {sum(f['is_anchor'] for f in f1)}/{len(rs)}"
              f" | F2 fewest bytes at anchor AUC: bytes {V[m]['f2_bytes'].mean():.2f} MB (SD {V[m]['f2_bytes'].std(ddof=1):.2f}), AUC {V[m]['f2_auc'].mean():.2f}; at or above the anchor's held-out AUC in {int((V[m]['f2_auc'] >= 100*a['auc']).sum())}/{len(rs)}; anchor fallback {sum(f['is_anchor'] for f in f2)}/{len(rs)}")
    for m in V:
        line(f"{m}: F1 held-out AUC - anchor", V[m]["f1_auc"] - 100 * a["auc"]); line(f"{m}: F2 held-out bytes - anchor (MB)", V[m]["f2_bytes"] - a["bytes"] / 1e6, "MB")
    for m in ("qlognehvi", "nsga2_pymoo", "mopso"):
        if m in V and "random" in V and V[m]["seeds"] == V["random"]["seeds"]:
            line(f"PRIMARY {m} - random: F1 held-out AUC (paired by optimizer seed)", V[m]["f1_auc"] - V["random"]["f1_auc"]); line(f"PRIMARY {m} - random: F2 held-out bytes (MB; negative is better)", V[m]["f2_bytes"] - V["random"]["f2_bytes"], "MB")
