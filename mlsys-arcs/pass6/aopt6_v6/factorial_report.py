"""POST HOC attribution of the cost-estimate gap (pass 6): 2x2x2 factorial of completion-time estimators, every cell with a fixed 20% deadline margin.
Factors: compute knowledge C (0: FLOPs-scaled one-time benchmark and payload size; 1: profiled cost table of the model), load L (0: ignored; 1: observed
load factor), bandwidth B (0: tier median; 1: observed). Outside the factorial: 'nominal' (payload over median bandwidth, no compute, no margin) and
'measured' (profiled table, observed load and bandwidth, AR(1) bandwidth forecast, 5% margin tuned on calibration runs).
Per held-out pair: TAA (pp) and deadline miss rate (%). Main effect of a factor = mean over the four settings of the other two factors of (on - off);
pairwise interaction = half the difference of the factor's effect with the other factor on and off (averaged over the third); Shapley value with
v(S) = outcome of the cell with the factors in S on. Intervals: paired 95% Student-t over the 20 pairs. Writes out/factorial_summary.json."""
import sys, os, json, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib6 import *
CELL = {(0, 0, 0): "proxy@bench20", (1, 0, 0): "proxy@prof20", (1, 1, 0): "proxy@prof20L", (1, 0, 1): "proxy@prof20B", (0, 1, 0): "proxy@fac010", (0, 0, 1): "proxy@fac001", (0, 1, 1): "proxy@fac011", (1, 1, 1): "proxy@fac111"}
F = ("compute", "load", "bandwidth"); OUT = {}
def get(reg, arm, seeds):
    J = []
    for s in seeds:
        f = f"{H}/out/runs/heldout/{reg}__{fn(arm)}__s{s}.json"
        if not os.path.exists(f): return None
        J.append(json.load(open(f)))
    return dict(taa=np.array([100 * j["auc"] for j in J]), miss=np.array([100 * j["sys"]["late"] / max(1, j["sys"]["attempts"]) for j in J]), late=sum(j["sys"]["late"] for j in J), att=sum(j["sys"]["attempts"] for j in J))
def rec(key, d): m, lo, hi, sd, n, p = ci(d); OUT[key] = dict(mean=float(m), lo=float(lo), hi=float(hi), n=int(n), p=float(p)); return f"{m:+6.2f} [{lo:+6.2f},{hi:+6.2f}]"
for reg, seeds, lab in (("cifarp_ordinary", range(10200, 10220), "resnet"), ("n200k20_ordinary", range(10000, 10020), "n200k20"), ("ordinary", range(9800, 9820), "cnn")):
    print("===", reg); V = {c: get(reg, a, seeds) for c, a in CELL.items()}; nom = get(reg, "proxy@nominal", seeds); mea = get(reg, "proxy", seeds); bench = get(reg, "proxy@bench", seeds)
    for nm, x in (("nominal", nom), ("bench (no margin)", bench), ("measured", mea)):
        if x: OUT[f"{lab}|level|{nm.split()[0] if nm != 'bench (no margin)' else 'bench'}"] = dict(taa=float(x["taa"].mean()), miss=100 * x["late"] / x["att"]); print(f"   {nm:28s} TAA {x['taa'].mean():6.2f}  miss rate {100 * x['late'] / x['att']:5.1f}%")
    for c in sorted(CELL):
        x = V[c]
        if x: OUT[f"{lab}|level|fac{c[0]}{c[1]}{c[2]}"] = dict(taa=float(x["taa"].mean()), miss=100 * x["late"] / x["att"]); print(f"   C{c[0]} L{c[1]} B{c[2]}  {CELL[c]:16s}     TAA {x['taa'].mean():6.2f}  miss rate {100 * x['late'] / x['att']:5.1f}%")
        else: print(f"   C{c[0]} L{c[1]} B{c[2]}  {CELL[c]:16s}     missing")
    if any(V[c] is None for c in CELL) or nom is None or mea is None: print("   incomplete"); continue
    for m, unit in (("taa", "pp"), ("miss", "points of miss rate")):
        v = {c: V[c][m] for c in CELL}; print(f"   --- {m} ({unit})")
        for k, f in enumerate(F):
            on = [c for c in CELL if c[k] == 1]; d = np.mean([v[c] - v[tuple(0 if j == k else c[j] for j in range(3))] for c in on], 0); print(f"   main effect {f:10s} {rec(f'{lab}|{m}|main|{f}', d)}")
        for k1, k2 in ((0, 1), (0, 2), (1, 2)):
            k3 = 3 - k1 - k2; d = []
            for z in (0, 1):
                def cell(a, b): c = [0, 0, 0]; c[k1] = a; c[k2] = b; c[k3] = z; return v[tuple(c)]
                d.append(0.5 * ((cell(1, 1) - cell(0, 1)) - (cell(1, 0) - cell(0, 0))))
            print(f"   interaction {F[k1]} x {F[k2]:10s} {rec(f'{lab}|{m}|inter|{F[k1]}x{F[k2]}', np.mean(d, 0))}")
        sh = {}
        for k, f in enumerate(F):
            tot = 0
            for perm in itertools.permutations(range(3)):
                S = [0, 0, 0]
                for j in perm:
                    if j == k: a = v[tuple(S)]; S[j] = 1; tot = tot + (v[tuple(S)] - a); break
                    S[j] = 1
            sh[f] = tot / 6.0; print(f"   Shapley {f:10s} {rec(f'{lab}|{m}|shapley|{f}', sh[f])}")
        gap = mea[m] - nom[m]; base = v[(0, 0, 0)] - nom[m]; rest = mea[m] - v[(1, 1, 1)]; full = v[(1, 1, 1)] - v[(0, 0, 0)]
        print(f"   gap measured - nominal        {rec(f'{lab}|{m}|gap', gap)}"); print(f"   benchmark+margin - nominal    {rec(f'{lab}|{m}|base', base)}"); print(f"   all three factors (C1L1B1 - C0L0B0) {rec(f'{lab}|{m}|full', full)}"); print(f"   measured - C1L1B1 (forecast, 5% margin) {rec(f'{lab}|{m}|rest', rest)}")
        print(f"   measured - C0L0B0 (strongest non-measured estimator) {rec(f'{lab}|{m}|measured-bench20', mea[m] - v[(0, 0, 0)])}")
        g = gap.mean(); parts = dict(base=base.mean() / g, rest=rest.mean() / g, **{f: sh[f].mean() / g for f in F}); OUT[f"{lab}|{m}|share"] = {k: round(100 * x, 1) for k, x in parts.items()}
        print("   share of the measured - nominal gap (%): " + ", ".join(f"{k} {100 * x:.0f}" for k, x in parts.items()))
    dom = max(F, key=lambda f: OUT[f"{lab}|taa|shapley|{f}"]["mean"]); OUT[f"{lab}|dominant"] = dom; print("   largest Shapley value (TAA):", dom)
# prediction error of the FLOPs-scaled benchmark per device
import controllers6 as C
t6 = json.load(open(f"{H}/out/cost_table6.json")); t2 = json.load(open(f"{H}/out/cost_table2.json"))["cnn"]["tiers"]; W = C.W; W.STEPS.setdefault("resnet18p", 5); sc = C.macs("resnet18p") * 5 / (C.macs("cnn") * 30); OUT["flops"] = dict(macs_cnn=C.macs("cnn"), macs_resnet=C.macs("resnet18p"), job_ratio=sc, devices={})
print("=== FLOPs-scaled benchmark against the profiled ResNet-18 training time (s); job ratio %.1f" % sc)
for d in ("ws_gpu", "ws_cpu", "pi5", "pi4", "pi3"):
    pr = t2[d]["train_s"] * sc; me = t6["resnet18p"]["tiers"][d]["train_s"]; OUT["flops"]["devices"][d] = dict(benchmark_cnn_s=t2[d]["train_s"], predicted_s=pr, measured_s=me, error_pct=100 * (pr / me - 1)); print(f"   {d:7s} benchmark {t2[d]['train_s']:.3f}  predicted {pr:6.1f}  measured {me:6.1f}  error {100 * (pr / me - 1):+5.0f}%")
json.dump(OUT, open(f"{H}/out/factorial_summary.json", "w"), indent=1)
