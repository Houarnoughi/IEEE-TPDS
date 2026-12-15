"""Pass-5 analysis of the frozen contrast families (held-out replay pairs 9800-9819) and of physical versus replay."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib5 import *
M = json.load(open(f"{H}/manifests/ARCSOPT_PASS5_v1.json")); S = range(9800, 9820); SO = range(9800, 9810); RULE = "rule:excl:2.0+div"; D = lambda r, a, b, s=S: diff("heldout", r, a, b, s)
P4 = ["ordinary", "skew", "quality80", "skew_quality80", "noise30", "skew_noise30", "classdep40", "skew_classdep40", "featperm", "skew_featperm"]; NEW = ["dup", "skew_dup", "remap", "skew_remap"]; FEM = ["fem_natural", "fem_noise30", "fem_classdep40"]
FAM = dict(uniform=["quality80", "skew_quality80", "noise30", "skew_noise30"], classdep=["classdep40", "skew_classdep40"], feat=["featperm", "skew_featperm"], dup=["dup", "skew_dup"], remap=["remap", "skew_remap"])
P4HO = {r: v["greedy_lcval-div"]["mean"] for r, v in json.load(open(os.path.expanduser("~/mlsys-arcs/pass4/out/heldout_summary.json"))).items()}
def verdict(d): m, lo, hi, *_ = ci(d); return "HELPS" if (m >= 1.0 and lo > 0) else "HURTS" if hi < 0 else "no clear effect"
def pooled(regs, a, b): return np.mean([D(r, a, b) for r in regs], 0)          # per-pair mean over regimes (same pairs in every regime)
out = {}
print("=== F1. Rival explanation: simple loss rule + coverage (%s) versus lcval+div; AUC pp, 20 held-out pairs; Holm over 14 regimes" % RULE)
rows = [(r, D(r, "lcval+div", "proxy"), D(r, RULE, "proxy"), D(r, "lcval+div", RULE)) for r in P4 + NEW]; adj = holm([ci(x[3])[5] for x in rows])
for (r, a, b, c), p in zip(rows, adj):
    sh = f"{100*b.mean()/a.mean():4.0f}%" if a.mean() >= 1.0 else "  n/a"; print(f"  {r:16s} lcval+div-proxy {fmt(a)} {verdict(a):15s} | rule-proxy {fmt(b)} {verdict(b):15s} | lcval+div-rule {fmt(c)} Holm p {p:.3f} | rule explains {sh}" + (f" | pass-4 held-out {P4HO[r]:+.2f}" if r in P4HO else ""))
    out[r] = dict(lcval=float(a.mean()), rule=float(b.mean()), diff=float(c.mean()), diff_lo=float(ci(c)[1]), diff_hi=float(ci(c)[2]), holm_p=float(p), lcval_verdict=verdict(a), rule_verdict=verdict(b))
a, b, c = pooled(P4, "lcval+div", "proxy"), pooled(P4, RULE, "proxy"), pooled(P4, "lcval+div", RULE); print(f"  POOLED ten pass-4 regimes: lcval+div-proxy {fmt(a)} | rule-proxy {fmt(b)} | lcval+div-rule {fmt(c)} | rule explains {100*b.mean()/a.mean():.0f}% of the gain (pass-4 held-out mean {np.mean([P4HO[r] for r in P4]):+.2f})")
out["pooled_p4"] = dict(lcval=float(a.mean()), rule=float(b.mean()), diff=float(c.mean()), diff_lo=float(ci(c)[1]), diff_hi=float(ci(c)[2]), share=float(b.mean() / a.mean()))
for r in NEW:
    o = D(r, "oracle", "proxy", SO); rn = D(r, "proxy", "random")
    if len(o): print(f"  {r:16s} headroom oracle-proxy {fmt(o)} | proxy-random {fmt(rn)}")
print("\n=== F2. Leave-one-defect-family-out (lcval features, pass-4 fitting procedure); in-family reference = fit on all 14 regimes; Holm over 12")
rows = [(f, r, D(r, f"m:lofo_{f}+div", "proxy"), D(r, "m:all14+div", "proxy"), D(r, f"m:lofo_{f}+div", "m:all14+div")) for f, v in FAM.items() for r in v]; adj = holm([ci(x[2])[5] for x in rows])
for (f, r, a, b, c), p in zip(rows, adj): print(f"  {r:16s} left out: lofo-proxy {fmt(a)} {verdict(a):15s} Holm p {p:.3f} | in-family all14-proxy {fmt(b)} | lofo-all14 {fmt(c)}"); out[f"lofo_{r}"] = dict(lofo=float(a.mean()), all14=float(b.mean()), verdict=verdict(a), holm_p=float(p))
for f, v in FAM.items():
    a = pooled(v, f"m:lofo_{f}+div", "proxy"); b = pooled(v, "m:all14+div", "proxy"); o = np.mean([D(r, "oracle", "proxy", SO).mean() for r in v]) if f in ("dup", "remap") else None
    print(f"  family {f:9s}: left-out {fmt(a)} | in-family {fmt(b)} | retained {100*a.mean()/b.mean():.0f}%" + (f" | headroom {o:.2f}: recovered left-out {100*a.mean()/o:.0f}% vs in-family {100*b.mean()/o:.0f}%" if o else "")); out[f"family_{f}"] = dict(lofo=float(a.mean()), all14=float(b.mean()))
for r in P4 + NEW:
    x = D(r, "m:all14+div", "lcval+div")
    if len(x): out[f"all14_vs_frozen_{r}"] = float(x.mean())
print("  all-14 fit minus frozen pass-4 model, per regime:", {r: round(out[f"all14_vs_frozen_{r}"], 2) for r in P4 + NEW if f"all14_vs_frozen_{r}" in out})
print("\n=== F3. Validation-set provenance: clean V (training-file images never given to clients) versus pass-4 V (test-file positions 4800-4999)")
for r in P4: print(f"  {r:16s} clean-V minus test-file-V {fmt(D(r, 'lcval+div', 'lcval+div@pool'))}")
x = pooled(P4, "lcval+div", "lcval+div@pool"); m, lo, hi, *_ = ci(x); print(f"  POOLED ten regimes: {fmt(x)} -> " + ("EQUIVALENT within +-1.0 pp" if lo > -1.0 and hi < 1.0 else "not shown equivalent")); out["provenance"] = dict(mean=float(m), lo=float(lo), hi=float(hi))
SR = ["ordinary", "skew", "quality80", "noise30", "classdep40"]
for o in ("mis25", "shift"):
    for r in SR: print(f"  {r:16s} {o:5s}: lcval+div@{o} - proxy {fmt(D(r, f'lcval+div@{o}', 'proxy'))} {verdict(D(r, f'lcval+div@{o}', 'proxy')):15s} | minus clean-V lcval+div {fmt(D(r, f'lcval+div@{o}', 'lcval+div'))}")
    x = pooled(SR, f"lcval+div@{o}", "lcval+div"); y = pooled(SR, f"lcval+div@{o}", "proxy"); z = pooled(SR, "lcval+div", "proxy"); print(f"  POOLED five regimes, {o}: minus clean V {fmt(x)} | gain over proxy {fmt(y)} (clean V {z.mean():+.2f})"); out[f"vsens_{o}"] = dict(delta=float(x.mean()), gain=float(y.mean()), clean=float(z.mean()))
print("\n=== F4. Prior-work server-side trust methods (same decoder, budget and clean V); Holm over 36 for lcval+div minus prior")
PR = {"FLTrust aggregation": "proxy@fltrust", "FLTrust score as selection": "fltrust", "ClipFL-style": "proxy@clipfl:0.33"}; R12 = P4 + ["dup", "skew_dup"]; rows = [(n, r, D(r, a, "proxy"), D(r, "lcval+div", a)) for n, a in PR.items() for r in R12]; adj = holm([ci(x[3])[5] for x in rows])
for (n, r, a, c), p in zip(rows, adj): print(f"  {n:26s} {r:16s} prior-proxy {fmt(a)} {verdict(a):15s} | lcval+div-prior {fmt(c)} Holm p {p:.3f}")
for n, a in PR.items():
    x = pooled(P4, a, "proxy"); y = pooled(P4, "lcval+div", a); z = pooled(P4, RULE, a); print(f"  POOLED ten pass-4 regimes, {n}: prior-proxy {fmt(x)} | lcval+div-prior {fmt(y)} | rule-prior {fmt(z)} | helps/none/hurts over 12 regimes: " + "/".join(str(sum(verdict(D(r, a, 'proxy')) == v for r in R12)) for v in ("HELPS", "no clear effect", "HURTS"))); out[f"prior_{a}"] = dict(gain=float(x.mean()), lcval_minus=float(y.mean()), lo=float(ci(y)[1]), hi=float(ci(y)[2]))
print("\n=== F5. FEMNIST digits, writers as clients (replay, 20 held-out pairs); Holm over 9 for the signal arms")
x = D("fem_natural", "proxy", "proxy@nominal"); print(f"  cost: proxy measured - nominal estimates (fem_natural) {fmt(x)}"); out["fem_cost"] = dict(mean=float(x.mean()), lo=float(ci(x)[1]), hi=float(ci(x)[2]))
rows = [(r, a, D(r, a, "proxy")) for r in FEM for a in ("lcval+div", "m:fem+div", RULE)]; adj = holm([ci(x[2])[5] for x in rows])
for r in FEM:
    o = D(r, "oracle", "proxy", SO); print(f"  {r:15s} proxy AUC {100*np.mean(list(load('heldout', r, 'proxy', S).values())):.2f} | headroom {fmt(o)} | proxy-random {fmt(D(r, 'proxy', 'random'))}")
    for (rr, a, x), p in zip(rows, adj):
        if rr == r: print(f"      {a:18s} - proxy {fmt(x)} {verdict(x):15s} Holm p {p:.3f}" + (f" | share of headroom {100*D(r, a, 'proxy', SO).mean()/o.mean():.0f}%" if o.mean() >= 1 else "")); out[f"{r}|{a}"] = dict(mean=float(x.mean()), lo=float(ci(x)[1]), hi=float(ci(x)[2]), verdict=verdict(x))
    print(f"      lcval+div - rule {fmt(D(r, 'lcval+div', RULE))} | m:fem+div - rule {fmt(D(r, 'm:fem+div', RULE))} | CP-SAT - Greedy with m:fem {fmt(D(r, 'cpsat:m:fem', 'm:fem'))} | coverage step: m:fem+div - m:fem {fmt(D(r, 'm:fem+div', 'm:fem'))}")
    dm = load("heldout", r, "cpsat:m:fem", S, "decision_ms_mean"); gm = load("heldout", r, "m:fem", S, "decision_ms_mean"); print(f"      decision time: CP-SAT {np.mean(list(dm.values())):.1f} ms, Greedy {np.mean(list(gm.values())):.1f} ms")
json.dump(out, open(f"{H}/out/heldout_summary.json", "w"), indent=1)
P = json.load(open(f"{H}/manifests/PHYSICAL_v1.json")); print("\n=== Physical FEMNIST episodes versus calibrated replay of the same episodes"); DEVS = ["ws_gpu", "ws_cpu", "pi5", "pi4", "pi3"]
for exp, X in P["experiments"].items():
    arms = X["arms"]; rows = {(k, a): {e: json.load(open(f)) for e in range(len(X["episode_seeds"])) for f in [f"{H}/out/phys/{k}_{exp}_{a.replace('+', '-').replace(':', '_').replace('@', '_at_')}_ep{e}.json"] if os.path.exists(f)} for k in ("physical", "replay") for a in arms}
    print(f"--- {exp} (regime {X['regime']}, {len(X['episode_seeds'])} preregistered episode seeds)")
    for k in ("physical", "replay"):
        for a in arms:
            v = list(rows[(k, a)].values())
            if v: print(f"  {k:8s} {a:18s} n {len(v)}: AUC {100*np.mean([r['auc'] for r in v]):.2f} failures {np.mean([r['failures'] for r in v]):.1f} successes {np.mean([r['successes'] for r in v]):.0f} rounds {np.mean([r['rounds'] for r in v]):.0f} bad-share {np.mean([r['bad_share_of_successes'] for r in v]):.2f}")
    pairs = [(arms[0], arms[-1])] + ([(arms[1], arms[3]), (arms[2], arms[3]), (arms[0], arms[2])] if len(arms) == 4 else [])
    for a, b in pairs:
        for k in ("physical", "replay"):
            es = [e for e in rows[(k, a)] if e in rows[(k, b)]]
            if len(es) > 1: print(f"  {k:8s} {a} - {b}: AUC {fmt([100 * (rows[(k, a)][e]['auc'] - rows[(k, b)][e]['auc']) for e in es])} | failures {fmt([rows[(k, a)][e]['failures'] - rows[(k, b)][e]['failures'] for e in es])}")
    for a in arms:
        es = [e for e in rows[("physical", a)] if e in rows[("replay", a)]]
        if len(es) > 1: print(f"  physical - replay AUC, {a:18s}: {fmt([100 * (rows[('physical', a)][e]['auc'] - rows[('replay', a)][e]['auc']) for e in es])}")
    by = {}
    for a in arms:
        for r in rows[("physical", a)].values():
            for g in r["log"]:
                for i, c in g["completions"].items():
                    if c is not None: by.setdefault(DEVS[int(i) % 5], []).append(c / g["predicted"][i])
    if by: print("  observed/predicted completion per attempt:", {d: f"{np.mean(by[d]):.2f} (n {len(by[d])})" for d in DEVS if d in by})
