"""Pass-4 analysis: development table, held-out replay verdicts per regime (frozen classification rule), physical versus replay."""
import json, os, sys, glob, numpy as np
from math import sqrt
from scipy.stats import t as tdist
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); M = json.load(open(f"{H}/manifests/ARCSOPT_PASS4_v1.json")); REG = list(json.load(open(f"{H}/manifests/REGIMES_v2.json"))["regimes"]); HELD = [x[0] for x in M["heldout"]["pairs"]]
def ci(d): d = np.asarray(d, float); n = len(d); sd = d.std(ddof=1) if n > 1 else float("nan"); hw = tdist.ppf(0.975, n - 1) * sd / sqrt(n) if n > 1 else float("nan"); return d.mean(), d.mean() - hw, d.mean() + hw, sd, n, int((d > 0).sum())
def fmt(d, unit="pp"): m, lo, hi, sd, n, pos = ci(d); return f"{m:+6.2f} {unit} [{lo:+6.2f}, {hi:+6.2f}] SD {sd:4.2f} pos {pos}/{n}"
def verdict(d): m, lo, hi, *_ = ci(d); return "HELPS" if (m >= 1.0 and lo > 0) else "HURTS" if hi < 0 else "no clear effect"
print("=== Development (seeds 100-109): see out/DEV_TABLE.txt\n" + open(f"{H}/out/DEV_TABLE.txt").read())
print("=== Held-out replay (20 fresh pairs; oracle on the first 10). Difference to the proxy, frozen verdict rule")
ARMS = [a.replace("+", "-") for a in M["heldout"]["arms"]]; summary = {}
for reg in REG:
    R = {a: {s: json.load(open(f)) for s in HELD for f in [f"{H}/out/heldout/{reg}__{a}__s{s}.json"] if os.path.exists(f)} for a in ARMS}
    if not R["greedy_proxy"]: continue
    d = lambda a, b: np.array([100 * (R[a][s]["auc"] - R[b][s]["auc"]) for s in HELD if s in R[a] and s in R[b]]); px = R["greedy_proxy"]
    print(f"\n--- {reg}: " + " | ".join(f"{a.replace('greedy_', '')} {100*np.mean([r['auc'] for r in v.values()]):.2f} (n {len(v)}, bad {np.mean([r['bad_share_of_successes'] for r in v.values()]):.2f}, fail {np.mean([r['failures'] for r in v.values()]):.1f})" for a, v in R.items() if v))
    head = None
    if R["oracle_value"]: h = d("oracle_value", "greedy_proxy"); head = h.mean(); print(f"  headroom oracle - proxy                 {fmt(h)}")
    if R["random_feasible"]: print(f"  proxy - random_feasible                 {fmt(d('greedy_proxy', 'random_feasible'))}")
    summary[reg] = dict(headroom=head)
    for a in ("greedy_lcval-div", "greedy_learned3", "greedy_lc-div", "greedy_proxy-div"):
        if R[a]:
            x = d(a, "greedy_proxy"); sh = ""
            if head: so = [s for s in HELD if s in R["oracle_value"] and s in R[a]]; sh = f" | {100*np.mean([R[a][s]['auc'] - px[s]['auc'] for s in so])*100/100/head*1:.0f}% of headroom" if False else f" | share of headroom {np.mean([100*(R[a][s]['auc'] - px[s]['auc']) for s in so])/head*100:.0f}%"
            print(f"  {a.replace('greedy_', ''):10s} - proxy                    {fmt(x)}  -> {verdict(x)}{sh}"); summary[reg][a] = dict(mean=float(x.mean()), lo=float(ci(x)[1]), hi=float(ci(x)[2]), verdict=verdict(x), n=len(x))
    if R["greedy_lcval-div"] and R["greedy_learned3"]: x = d("greedy_lcval-div", "greedy_learned3"); print(f"  lcval-div - learned3                    {fmt(x)}"); summary[reg]["best_minus_learned3"] = dict(mean=float(x.mean()), lo=float(ci(x)[1]), hi=float(ci(x)[2]))
json.dump(summary, open(f"{H}/out/heldout_summary.json", "w"), indent=1)
if all(k in summary and "greedy_lcval-div" in summary[k] for k in ("skew", "ordinary")):
    lo = [summary[k]["greedy_lcval-div"]["lo"] for k in ("skew", "ordinary")]; print(f"\nSkew bound (frozen rule): lower bounds skew {lo[0]:+.2f}, ordinary {lo[1]:+.2f} -> " + ("BOUNDED" if min(lo) > -1.0 else "NOT bounded") + ("; FIXED" if summary["skew"]["greedy_lcval-div"]["verdict"] == "HELPS" and min(lo) > -1.0 else "; not fixed"))
P = json.load(open(f"{H}/manifests/PHYSICAL_v1.json")); print("\n=== Physical end-to-end episodes versus calibrated replay of the same episodes"); DEVS = ["ws_gpu", "ws_cpu", "pi5", "pi4", "pi3"]
for exp, X in P["experiments"].items():
    arms = X["arms"]; rows = {(k, a): {e: json.load(open(f)) for e in range(len(X["episode_seeds"])) for f in [f"{H}/out/phys/{k}_{exp}_{a.replace('+', '-')}_ep{e}.json"] if os.path.exists(f)} for k in ("physical", "replay") for a in arms}
    print(f"\n--- experiment {exp} (regime {X['regime']}, {len(X['episode_seeds'])} preregistered episodes)")
    for k in ("physical", "replay"):
        for a in arms:
            v = list(rows[(k, a)].values())
            if v: print(f"  {k:8s} {a:13s} n {len(v):2d}: AUC {100*np.mean([r['auc'] for r in v]):.2f} final {100*np.mean([r['final_acc'] for r in v]):.1f} failures {np.mean([r['failures'] for r in v]):.1f} successes {np.mean([r['successes'] for r in v]):.0f} rounds {np.mean([r['rounds'] for r in v]):.0f} bad-share {np.mean([r['bad_share_of_successes'] for r in v]):.2f}")
    pairs = [(arms[0], arms[-1])] + ([(arms[1], arms[2]), (arms[0], arms[1])] if len(arms) == 3 else [])
    for a, b in pairs:
        for k in ("physical", "replay"):
            es = [e for e in rows[(k, a)] if e in rows[(k, b)]]
            if len(es) > 1: print(f"  {k:8s} {a} - {b}: AUC {fmt([100 * (rows[(k, a)][e]['auc'] - rows[(k, b)][e]['auc']) for e in es])} | failures {fmt([rows[(k, a)][e]['failures'] - rows[(k, b)][e]['failures'] for e in es], '')}")
    for a in arms:
        es = [e for e in rows[("physical", a)] if e in rows[("replay", a)]]
        if len(es) > 1: print(f"  physical - replay AUC, {a:13s}: {fmt([100 * (rows[('physical', a)][e]['auc'] - rows[('replay', a)][e]['auc']) for e in es])}")
    by = {}
    for a in arms:
        for r in rows[("physical", a)].values():
            for g in r["log"]:
                for i, c in g["completions"].items():
                    if c is not None: by.setdefault(DEVS[int(i) % 5], []).append(c / g["predicted"][i])
    if by: print("  observed/predicted completion per attempt:", {d: f"{np.mean(by[d]):.2f} (n {len(by[d])})" for d in DEVS if d in by})
