import json, os, sys, glob, numpy as np
from math import sqrt
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); M = json.load(open(f"{H}/manifests/ARCSOPT_PASS3_v1.json")); HELD = [x[0] for x in M["seeds"]["heldout"]]
TQ = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 9: 2.262, 19: 2.093}
def line(label, d, unit="pp"):
    d = np.asarray(d, float); n = len(d); sd = d.std(ddof=1); hw = TQ.get(n - 1, 2.1) * sd / sqrt(n); print(f"  {label:66s} {d.mean():+7.2f} {unit} SD {sd:5.2f} 95% t [{d.mean()-hw:+6.2f}, {d.mean()+hw:+6.2f}] pos {int((d>0).sum())}/{n}"); return d.mean()
print("=== 1-2. Headroom on development seeds (oracle = one-round hindsight selector, scored on half B)")
for r in ("ordinary", "skew", "quality", "skew_quality"):
    p = f"{H}/out/headroom_{r}.json"
    if os.path.exists(p):
        h = json.load(open(p)); c = h["contrasts"]; a = {k: 100 * np.mean(v) for k, v in h["auc"].items()}; x = c["oracle_value - greedy_proxy"]; y = c["greedy_proxy - random_feasible"]
        print(f"  {r:13s} greedy proxy {a['greedy_proxy']:.2f}  random-feasible {a['random_feasible']:.2f}  oracle {a['oracle_value']:.2f} | headroom {x['mean']:+.2f} pp [{x['lo']:+.2f}, {x['hi']:+.2f}] {x['pos']}/{x['n']} | proxy - random {y['mean']:+.2f} [{y['lo']:+.2f}, {y['hi']:+.2f}]")
print("\n=== 3. Value signals with Greedy, development seeds (gain over the pass-2 proxy; share of headroom)")
for r in ("ordinary", "skew", "quality", "skew_quality"):
    p = f"{H}/out/signals_dev_{r}.json"
    if os.path.exists(p): s = json.load(open(p)); print(f"  {r:13s} " + " | ".join(f"{k}: {v['gain']:+.2f} pp [{v['lo']:+.2f}, {v['hi']:+.2f}] = {100*v['share_of_headroom']:.0f}%" for k, v in s["recovery"].items()) + f" | bad-share proxy {s['bad_share']['proxy']:.2f} learned {s['bad_share']['learned']:.2f}")
g = json.load(open(f"{H}/out/gate3.json")); print("\n=== planning/RL gate with the learned signal (duty + quality regime, dev):", {k: (round(v["mean"], 2), round(v["lo"], 2), round(v["hi"], 2)) for k, v in g["contrasts"].items()}, "passes:", g["passes"])
ARMS = M["track_a"]["arms"]
for reg in M["regimes"]:
    R = {a: {s: json.load(open(f)) for s in HELD for f in [f"{H}/out/tracka/heldout_{reg}_{a}_s{s}.json"] if os.path.exists(f)} for a in ARMS}; R = {a: v for a, v in R.items() if v}
    if not R: continue
    print(f"\n=== Track A held-out, regime {reg} (test half B, {len(HELD)} pairs)")
    for a, rs in R.items():
        v = list(rs.values()); m = lambda k: np.mean([r[k] for r in v]); print(f"  {a:16s} n {len(v):2d} AUC {100*m('auc'):.2f} (SD {100*np.std([r['auc'] for r in v], ddof=1):.2f}) final {100*m('final_acc'):.1f} succ {m('successes'):.0f} fail {m('failures'):.1f} MB {m('bytes')/1e6:.1f} bad-share {m('bad_share_of_successes'):.2f} distinct {m('distinct_clients'):.1f} repairs {m('repairs'):.1f}" + (f" decision {m('decision_ms_mean'):.1f} ms" if 'decision_ms_mean' in v[0] else ""))
    d = lambda a, b: np.array([100 * (R[a][s]["auc"] - R[b][s]["auc"]) for s in HELD if s in R.get(a, {}) and s in R.get(b, {})])
    if "oracle_value" in R and "greedy_proxy" in R: head = line("held-out headroom: oracle_value - greedy_proxy", d("oracle_value", "greedy_proxy"))
    for sig in ("oort", "agree", "learned"):
        if f"greedy_{sig}" in R: g_ = line(("PRIMARY " if (sig == "learned" and reg == "quality") else "") + f"greedy_{sig} - greedy_proxy", d(f"greedy_{sig}", "greedy_proxy")); print(f"      = {100*g_/head:.0f}% of the held-out headroom")
    for sig in ("proxy", "learned"):
        if f"cpsat_{sig}" in R: line(f"search with the {sig} signal: cpsat_{sig} - greedy_{sig}", d(f"cpsat_{sig}", f"greedy_{sig}"))
    if "random_feasible" in R: line("greedy_proxy - random_feasible", d("greedy_proxy", "random_feasible")); line("greedy_learned - random_feasible", d("greedy_learned", "random_feasible"))
runs = [json.load(open(f)) for f in sorted(glob.glob(f"{H}/out/trackb/run_*.json"))]
if runs:
    T = json.load(open(f"{H}/manifests/TRACKB_v1.json")); print(f"\n=== 4. Track B, noise-aware selection ({len(runs)} optimizer runs)")
    for m in T["methods"]:
        rs = [r for r in runs if r["method"] == m]
        if rs: hv = np.array([r["hv_curve"] for r in rs]); print(f"  {m:12s} runs {len(rs)}: dev hypervolume n=24 {hv[:,23].mean():.4f} n=36 {hv[:,35].mean():.4f} (SD {hv[:,35].std(ddof=1):.4f}) | candidates {np.mean([r['reeval_candidates'] for r in rs]):.1f}, FL runs {np.mean([r['total_fl_runs'] for r in rs]):.0f}, wall {np.mean([r['wall_s'] for r in rs])/60:.1f} min | anchor fallback F1 {sum(r['finalists']['F1_best_auc_within_anchor_bytes'] == T_a for r in rs for T_a in [json.load(open(f'{H}/out/trackb/anchor_dev12.json'))['theta']])}/{len(rs)}, F2 {sum(r['finalists']['F2_fewest_bytes_at_anchor_auc'] == T_a for r in rs for T_a in [json.load(open(f'{H}/out/trackb/anchor_dev12.json'))['theta']])}/{len(rs)}")
    get = lambda m, o: next((r["hv_curve"][35] for r in runs if r["method"] == m and r["optimizer_seed"] == o), None); seeds = sorted({r["optimizer_seed"] for r in runs})
    for m in T["methods"][1:]:
        ss = [o for o in seeds if get(m, o) is not None and get("random", o) is not None]
        if len(ss) > 2: line(f"dev hypervolume @36: {m} - random", [100 * (get(m, o) - get("random", o)) for o in ss], "x0.01")
    p = f"{H}/out/trackb/heldout.json"
    if os.path.exists(p):
        hf = json.load(open(p)); a = hf["anchor"]; print(f"  held-out (20 pairs): anchor AUC {100*a['auc']:.2f}, {a['bytes']/1e6:.2f} MB"); V = {}
        for m in T["methods"]:
            rs = sorted([r for r in hf["runs"] if r["method"] == m], key=lambda r: r["optimizer_seed"])
            if not rs: continue
            V[m] = {k: (np.array([100 * r[k]["auc"] for r in rs]), np.array([r[k]["bytes"] / 1e6 for r in rs])) for k in ("F1", "F2", "naive_F1", "naive_F2")}; V[m]["seeds"] = [r["optimizer_seed"] for r in rs]
            line(f"{m}: noise-aware F1 held-out AUC - anchor", V[m]["F1"][0] - 100 * a["auc"]); line(f"{m}: noise-aware F2 held-out bytes - anchor", V[m]["F2"][1] - a["bytes"] / 1e6, "MB"); line(f"{m}:   F2 held-out AUC - anchor", V[m]["F2"][0] - 100 * a["auc"])
            line(f"{m}: pass-2 rule (3-run values) F1 held-out AUC - anchor", V[m]["naive_F1"][0] - 100 * a["auc"]); print(f"      F1 within anchor bytes on held-out {int((V[m]['F1'][1] <= a['bytes']/1e6).sum())}/{len(rs)}; F2 at or above anchor AUC {int((V[m]['F2'][0] >= 100*a['auc']).sum())}/{len(rs)}; F1 beats anchor AUC {int((V[m]['F1'][0] > 100*a['auc']).sum())}/{len(rs)}")
        for m in T["methods"][1:]:
            if m in V and V[m]["seeds"] == V["random"]["seeds"]: line(f"{m} - random: F1 held-out AUC", V[m]["F1"][0] - V["random"]["F1"][0]); line(f"{m} - random: F2 held-out bytes", V[m]["F2"][1] - V["random"]["F2"][1], "MB")
P = json.load(open(f"{H}/manifests/PHYSICAL_v2.json")); print("\n=== 5. Physical end-to-end episodes versus calibrated replay")
for exp, X in P["experiments"].items():
    a, b = X["controllers"]; rows = {}
    for kind in ("physical", "replay"):
        for c in (a, b):
            rows[(kind, c)] = {e: json.load(open(f)) for e in range(len(X["episode_seeds"])) for f in [f"{H}/out/phys/{kind}_{exp}_{c}_ep{e}.json"] if os.path.exists(f)}
    print(f" experiment '{exp}' ({X['data_regime']}): {a} vs {b}")
    for kind in ("physical", "replay"):
        for c in (a, b):
            v = list(rows[(kind, c)].values())
            if v: print(f"  {kind:8s} {c:16s} episodes {len(v)}: AUC {100*np.mean([r['auc'] for r in v]):.2f} final {100*np.mean([r['final_acc'] for r in v]):.1f} failures {np.mean([r['failures'] for r in v]):.1f} successes {np.mean([r['successes'] for r in v]):.0f} rounds {np.mean([r['rounds'] for r in v]):.0f} MB {np.mean([r['bytes'] for r in v])/1e6:.1f} bad-share {np.mean([r['bad_share_of_successes'] for r in v]):.2f}")
        es = [e for e in rows[(kind, a)] if e in rows[(kind, b)]]
        if len(es) > 1: line(f"{kind}: {a} - {b} (AUC)", [100 * (rows[(kind, a)][e]["auc"] - rows[(kind, b)][e]["auc"]) for e in es]); line(f"{kind}: {a} - {b} (failures)", [rows[(kind, a)][e]["failures"] - rows[(kind, b)][e]["failures"] for e in es], "")
    es = [e for e in rows[("physical", a)] if e in rows[("replay", a)]]
    if es:
        for c in (a, b): line(f"physical - replay AUC, {c}", [100 * (rows[("physical", c)][e]["auc"] - rows[("replay", c)][e]["auc"]) for e in es if e in rows[("physical", c)] and e in rows[("replay", c)]])
    by = {}
    for c in (a, b):
        for r in rows[("physical", c)].values():
            for g_ in r["log"]:
                for i, comp in g_["completions"].items():
                    if comp is not None: by.setdefault(["ws_gpu", "ws_cpu", "pi5", "pi4", "pi3"][int(i) % 5], []).append((comp, g_["predicted"][i]))
    print("  per-attempt observed / predicted completion by device:", {d: f"n {len(v)} mean ratio {np.mean([x/y for x, y in v]):.2f} (obs {np.mean([x for x, _ in v]):.2f}s pred {np.mean([y for _, y in v]):.2f}s)" for d, v in by.items()})
