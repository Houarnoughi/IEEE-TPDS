"""POST HOC (2026-11-25): real annotation noise. CIFAR-10N human labels (Wei et al., ICLR 2022; CC BY-NC 4.0) with the pretrained ResNet-18 setup of
cifarp_ordinary, 20 held-out pairs 10400-10419 (never used before). Regimes: cifarn_aggre (every client, 'aggregate' labels, 9.0% wrong),
cifarn_worst (every client, 'worst' labels, 40.2% wrong), cifarn_worst3 (one third of the clients with 'worst' labels, the others clean).
Contrasts: measured - nominal costs; each of tuned Oort, loss rule, FLTrust score, learned signal against the naive utility and against tuned Oort;
naive - random. Paired 95% t intervals over pairs; Holm over the 12 signal-versus-naive tests. Writes out/cifar10n_summary.json."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib6 import *
S = range(10400, 10420); OO = "oort:c0.95:b10"; ARMS = dict(naive="proxy", nominal="proxy@nominal", oort=OO, rule="rule:excl:2.0+div", trust="fltrust", learned="lcval+div", random="random"); OUT = {}; tests = []
def get(reg, arm):
    J = []
    for s in S:
        f = f"{H}/out/runs/heldout/{reg}__{fn(arm)}__s{s}.json"
        if not os.path.exists(f): return None
        J.append(json.load(open(f)))
    return J
for reg in ("cifarn_aggre", "cifarn_worst", "cifarn_worst3"):
    print("===", reg); R = {k: get(reg, a) for k, a in ARMS.items()}; T = {k: np.array([100 * j["auc"] for j in v]) for k, v in R.items() if v}
    for k, v in R.items():
        if not v: print(f"   {k}: incomplete"); continue
        miss = 100 * sum(j["sys"]["late"] for j in v) / sum(j["sys"]["attempts"] for j in v); bad = np.mean([j.get("bad_share_of_successes") or 0 for j in v]); OUT[f"{reg}|level|{k}"] = dict(taa=float(T[k].mean()), miss=float(miss), bad=float(bad), final=float(100 * np.mean([j["final_acc"] for j in v]))); print(f"   {k:8s} TAA {T[k].mean():6.2f} final {OUT[f'{reg}|level|{k}']['final']:5.1f} | miss {miss:5.1f}% | noisy-client share of accepted updates {bad:.2f}")
    for a, b in (("naive", "nominal"), ("naive", "random"), ("oort", "naive"), ("rule", "naive"), ("trust", "naive"), ("learned", "naive"), ("rule", "oort"), ("trust", "oort"), ("learned", "oort"), ("learned", "rule")):
        if a in T and b in T:
            m, lo, hi, sd, n, p = ci(T[a] - T[b]); key = f"{reg}|{a}-{b}"; OUT[key] = dict(mean=float(m), lo=float(lo), hi=float(hi), n=int(n), p=float(p), verdict="helps" if m >= 1.0 and lo > 0 else "hurts" if hi < 0 else "no clear effect"); print(f"   {a:8s} - {b:8s} {fmt(T[a] - T[b])}  {OUT[key]['verdict']}")
            if b == "naive": tests.append(key)
adj = holm([OUT[k]["p"] for k in tests]) if tests else []
for k, a in zip(tests, adj): OUT[k]["holm_p"] = float(a)
print("=== Holm-adjusted p (signal - naive, %d tests): " % len(tests) + ", ".join(f"{k}: {a:.3f}" for k, a in zip(tests, adj)))
json.dump(OUT, open(f"{H}/out/cifar10n_summary.json", "w"), indent=1)
