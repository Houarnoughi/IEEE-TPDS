"""Frozen analysis of pass 1. Usage: analyze.py [a|b|all]"""
import json, os, sys, glob, numpy as np, torch
from math import sqrt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from aopt import search as S
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); M = json.load(open(f"{H}/manifests/ARCSOPT_PASS1_v1.json")); HELD = [x[0] for x in M["seeds"]["heldout"]]
TQ = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201}
def ci(d):
    d = np.asarray(d, float); n = len(d); sd = d.std(ddof=1); hw = TQ.get(n - 1, 2.1) * sd / sqrt(n); return d.mean(), sd, d.mean() - hw, d.mean() + hw, int((d > 0).sum()), n
def line(label, d, unit="pp"):
    m, sd, lo, hi, pos, n = ci(d); print(f"  {label:62s} {m:+7.2f} {unit} SD {sd:5.2f} 95% t [{lo:+6.2f}, {hi:+6.2f}] pos {pos}/{n}")
def at(curve, key, lim):
    a = curve[0][2]
    for t, b, acc in curve[1:]:
        if (t if key == "t" else b) > lim: break
        a = acc
    return a
def track_a():
    CT = ["static_tier", "random_feasible", "greedy_simple", "greedy_measured", "cpsat_1round", "planner_H4", "ppo_long", "ppo_myopic"]
    for reg in ("ordinary", "coupled", "nocap"):
        R = {}
        for c in CT:
            rs = {s: json.load(open(f)) for s in HELD for f in [f"{H}/out/tracka/heldout_{reg}_{c}_s{s}.json"] if os.path.exists(f)}
            if rs: R[c] = rs
        if not R: continue
        print(f"\n=== Track A, {reg} regime, held-out (test split, {len(HELD)} seed/trace pairs)")
        print("  controller        runs  AUC% (SD)     final%  acc@30s  acc@12.5MB  MB     s    rounds succ  fail  empty jain  t_target(s) [unreached]  repairs  decision ms mean/max")
        for c, rs in R.items():
            v = list(rs.values()); g = lambda k: np.mean([r[k] for r in v]); tt = [r["t_target"] for r in v if r["t_target"] is not None]
            print(f"  {c:16s} {len(v):4d}  {100*g('auc'):5.2f} ({100*np.std([r['auc'] for r in v], ddof=1):4.2f})  {100*g('final_acc'):5.1f}   {100*np.mean([at(r['curve'], 't', 30.0) for r in v]):5.1f}    {100*np.mean([at(r['curve'], 'b', 12.5e6) for r in v]):5.1f}    {g('bytes')/1e6:5.1f} {g('elapsed'):5.0f} {g('rounds'):5.0f} {g('successes'):5.0f} {g('failures'):5.1f} {g('no_contributor_rounds'):5.1f} {g('jain'):.2f}  {np.mean(tt) if tt else float('nan'):6.1f} [{len(v)-len(tt)}]   {g('repairs'):6.1f}   {g('decision_ms_mean'):7.2f}/{np.max([r['decision_ms_max'] for r in v]):7.1f}")
        for c in ("cpsat_1round", "planner_H4"):
            if c in R:
                st = [r["solver"] for r in R[c].values()]; print(f"  {c} solver: solves {sum(s['solves'] for s in st)}, optimal {sum(s['optimal'] for s in st)}, feasible-only {sum(s['feasible_only'] for s in st)}, fallbacks {sum(s['fallbacks'] for s in st)}, max gap {max(s['max_gap'] for s in st):.4f}, mean solve {np.mean([s['mean_wall_ms'] for s in st]):.1f} ms")
        def d(a, b, key="auc"):
            ss = [s for s in HELD if s in R.get(a, {}) and s in R.get(b, {})]; return np.array([100 * (R[a][s][key] - R[b][s][key]) for s in ss])
        print("  paired contrasts on AUC (percentage points):")
        for lab, a, b in (("1 profiling: greedy_measured - greedy_simple", "greedy_measured", "greedy_simple"), ("2 one-round search: cpsat_1round - greedy_measured", "cpsat_1round", "greedy_measured"), ("3 planning: planner_H4 - cpsat_1round", "planner_H4", "cpsat_1round"),
                          ("4a learning: ppo_long - greedy_measured (strongest non-RL on dev)", "ppo_long", "greedy_measured"), ("4b horizon: ppo_long - ppo_myopic", "ppo_long", "ppo_myopic"), ("   ppo_myopic - greedy_measured", "ppo_myopic", "greedy_measured"),
                          ("   greedy_measured - static_tier", "greedy_measured", "static_tier"), ("   greedy_measured - random_feasible", "greedy_measured", "random_feasible")):
            if a in R and b in R and len(d(a, b)) > 2: line(lab, d(a, b))
        if "greedy_measured" in R and "greedy_simple" in R: line("   failures: greedy_measured - greedy_simple (count)", d("greedy_measured", "greedy_simple", "failures") / 100, "")
        if "cpsat_1round" in R and "greedy_measured" in R: line("   final accuracy: cpsat_1round - greedy_measured", d("cpsat_1round", "greedy_measured", "final_acc"))
    print("\n=== RL training cost (development split, training seeds 1000-1399)")
    for f in sorted(glob.glob(f"{H}/out/ppo/*.pt")):
        k = torch.load(f, weights_only=False); h = k["hist"]; print(f"  {os.path.basename(f):28s} gamma {k['gamma']}: warm start {k.get('bc', {})}; PPO iterations {len(h)}, FL episodes incl. warm start {k.get('episodes', h[-1]['episodes'])}, env steps {h[-1]['env_steps']}, wall {k.get('train_wall_s', h[-1]['wall_s'])/60:.1f} min; "
                                                                             f"training-seed AUC first 5 iters {100*np.mean([x['auc'] for x in h[:5]]):.2f} -> last 5 {100*np.mean([x['auc'] for x in h[-5:]]):.2f}")
def track_b():
    runs = [json.load(open(f)) for f in sorted(glob.glob(f"{H}/out/trackb/search_*.json"))]; meth = M["track_b"]["methods"]; print(f"\n=== Track B: search efficiency on the development bundle ({len(runs)} optimizer runs)")
    print("  hypervolume (normalised; reference AUC 0.50 / 80 MB) after n expensive evaluations, mean (SD) over optimizer seeds")
    for m in meth:
        rs = [r for r in runs if r["method"] == m]
        if not rs: continue
        hv = np.array([r["hv_curve"] for r in rs]); print(f"  {m:16s} runs {len(rs)}: " + "  ".join(f"n={n}: {hv[:, n-1].mean():.4f} ({hv[:, n-1].std(ddof=1) if len(rs) > 1 else 0:.4f})" for n in (12, 24, 36, 48, 60)) +
              f" | search wall {np.mean([r['wall_s'] for r in rs])/60:.1f} min, optimizer overhead {np.mean([r['optimizer_overhead_s'] for r in rs]):.1f} s, FL runs {np.mean([r['fl_runs'] for r in rs]):.0f}, unique evals {np.mean([r['unique_evaluations'] for r in rs]):.1f}, duplicates/cache hits {np.mean([r['cache_hits'] for r in rs]):.1f}")
    seeds = sorted({r["optimizer_seed"] for r in runs}); get = lambda m, o, n: next((r["hv_curve"][n - 1] for r in runs if r["method"] == m and r["optimizer_seed"] == o), None)
    for n in (36, 60):
        for m in meth[1:]:
            ss = [o for o in seeds if get(m, o, n) is not None and get("random", o, n) is not None]
            if len(ss) > 2: line(f"HV@{n}: {m} - random (paired by optimizer seed, shared initial design)", [100 * (get(m, o, n) - get("random", o, n)) for o in ss], "x0.01")
    for a, b in (("mobo_gp_parego", "ga_nsga2"), ("mobo_gp_parego", "pso_mopso"), ("ga_nsga2", "pso_mopso")):
        ss = [o for o in seeds if get(a, o, 60) is not None and get(b, o, 60) is not None]
        if len(ss) > 2: line(f"HV@60: {a} - {b}", [100 * (get(a, o, 60) - get(b, o, 60)) for o in ss], "x0.01")
    allp = np.array([[h["auc"], h["bytes"] / 1e6] for r in runs for h in r["history"]]); print(f"  development objective ranges over all {len(allp)} evaluations: AUC {allp[:,0].min():.3f}-{allp[:,0].max():.3f}, bytes {allp[:,1].min():.1f}-{allp[:,1].max():.1f} MB; corr(AUC, bytes) {np.corrcoef(allp[:,0], allp[:,1])[0,1]:+.2f}")
    p = f"{H}/out/trackb/heldout_finalists.json"
    if not os.path.exists(p): return
    hf = json.load(open(p)); a = hf["anchor_heldout"]; print(f"\n=== Track B: held-out finalists (test split, 12 pairs). Untuned anchor: dev AUC {100*hf['anchor_dev']['auc']:.2f} / {hf['anchor_dev']['bytes']/1e6:.1f} MB; held-out AUC {100*a['auc']:.2f} / {a['bytes']/1e6:.1f} MB")
    an = S.norm(a["auc"], a["bytes"]); HV = {}
    for m in meth:
        rs = [r for r in hf["runs"] if r["method"] == m]
        if not rs: continue
        for k in ("max_auc", "knee", "min_bytes_at_anchor_quality"):
            au = np.array([r["finalists"][k]["heldout"]["auc"] for r in rs]); by = np.array([r["finalists"][k]["heldout"]["bytes"] for r in rs]); pa = np.array([[x["auc"] for x in r["finalists"][k]["heldout"]["per_run"]] for r in rs]); aa = np.array([x["auc"] for x in a["per_run"]])
            dd = 100 * (pa - aa).mean(1); print(f"  {m:16s} {k:28s} held-out AUC {100*au.mean():.2f} (SD over runs {100*au.std(ddof=1):.2f}) bytes {by.mean()/1e6:5.1f} MB | vs anchor: AUC {dd.mean():+.2f} pp, bytes {100*(by.mean()/a['bytes']-1):+.0f}% | dominates anchor in {int(sum((x >= a['auc']) and (y <= a['bytes']) for x, y in zip(au, by)))}/{len(rs)} runs")
        HV[m] = {r["optimizer_seed"]: S.hypervolume(np.array([S.norm(f["heldout"]["auc"], f["heldout"]["bytes"]) for f in r["finalists"].values()])) for r in rs}
        print(f"  {m:16s} held-out hypervolume of the 3 finalists: mean {np.mean(list(HV[m].values())):.4f} (SD {np.std(list(HV[m].values()), ddof=1):.4f}); anchor alone {S.hypervolume(an[None]):.4f}")
    for m in meth[1:]:
        ss = [o for o in HV.get(m, {}) if o in HV.get("random", {})]
        if len(ss) > 2: line(f"held-out finalist HV: {m} - random (paired by optimizer seed)", [100 * (HV[m][o] - HV["random"][o]) for o in ss], "x0.01")
which = sys.argv[1] if len(sys.argv) > 1 else "all"
if which in ("a", "all"): track_a()
if which in ("b", "all"): track_b()
