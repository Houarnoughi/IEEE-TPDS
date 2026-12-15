"""POST HOC idle-device split: on the physical cost episodes of passes 3-6 (small models, no injected load), replay with nominal,
benchmark-scaled + 20% margin and measured estimates on the same traces; device values (nominal, measured) next to them.
Paired 95% t intervals over the episodes of each experiment. Writes out/idle_split_summary.json."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib6 import *
OUT = {}; f4 = lambda a: a.replace("+", "-").replace(":", "_").replace("@", "_at_")
def old(ps, exp, n, darm):
    R = {a: [json.load(open(f"{H}/out/idle_split/p{ps}_{exp}_{a}_ep{e}.json")) for e in range(n)] for a in ("measured", "nominal", "bench20", "prof20")}; P = os.path.expanduser(f"~/mlsys-arcs/pass{ps}/out/phys")
    dev = {a: [json.load(open(f"{P}/physical_{exp}_{darm[a]}_ep{e}.json")) for e in range(n)] for a in ("measured", "nominal")}; return R, dev
def p6(exp, n):
    g = lambda kind, arm, e: f"{H}/out/phys/{kind}_{exp}_{f4(arm)}_ep{e}.json"
    if not all(os.path.exists(g("replay", a, e)) for e in range(n) for a in ("proxy@bench20", "proxy@prof20")): return None, None
    def rd(kind, arm):
        J = [json.load(open(g(kind, arm, e))) for e in range(n)]; return [dict(auc=j["auc"], late=j["failures"], attempts=j["failures"] + j["successes"]) for j in J]
    return {"measured": rd("replay", "proxy"), "nominal": rd("replay", "proxy@nominal"), "bench20": rd("replay", "proxy@bench20"), "prof20": rd("replay", "proxy@prof20")}, {"measured": rd("physical", "proxy"), "nominal": rd("physical", "proxy@nominal")}
SETS = [("p3", "Pass 3, FMNIST", lambda: old(3, "cost", 6, dict(measured="greedy_measured", nominal="greedy_nominal"))), ("p4", "Pass 4, FMNIST", lambda: old(4, "cost", 12, dict(measured="proxy", nominal="proxy_nominal"))), ("p5", "Pass 5, FEMNIST", lambda: old(5, "fem_cost", 8, dict(measured="proxy", nominal="proxy_at_nominal"))),
        ("p6ctl", "Pass 6, controlled", lambda: p6("ctl_cost", 12)), ("p6cont", "Pass 6, contended", lambda: p6("cont_cost", 8)), ("p6nopi4", "Pass 6, no Pi 4B", lambda: p6("nopi4_cost", 8))]
pool = {k: [] for k in ("mb", "bn", "mn", "dev", "pb", "mp")}
for key, title, fn_ in SETS:
    R, dev = fn_()
    if R is None: print(f"{title}: replay with the benchmark estimator not finished"); continue
    t = {a: np.array([100 * j["auc"] for j in R[a]]) for a in R}; miss = {a: 100 * sum(j.get("late", 0) for j in R[a]) / max(1, sum(j.get("attempts", 1) for j in R[a])) for a in R}
    if "failures" in dev["measured"][0]: dmiss = {a: 100 * sum(j["failures"] for j in dev[a]) / sum(j["failures"] + j["successes"] for j in dev[a]) for a in dev}
    else: dmiss = {a: 100 * sum(j["late"] for j in dev[a]) / sum(j["attempts"] for j in dev[a]) for a in dev}
    dd = np.array([100 * (x["auc"] - y["auc"]) for x, y in zip(dev["measured"], dev["nominal"])]); o = dict(n=len(dd), miss=miss, dev_miss=dmiss)
    for k, d in (("prof20-bench20", t["prof20"] - t["bench20"]), ("measured-prof20", t["measured"] - t["prof20"]), ("prof20-nominal", t["prof20"] - t["nominal"]), ("measured-bench20", t["measured"] - t["bench20"]), ("bench20-nominal", t["bench20"] - t["nominal"]), ("measured-nominal", t["measured"] - t["nominal"]), ("device_measured-nominal", dd)): m, lo, hi, sd, n, p = ci(d); o[k] = dict(mean=float(m), lo=float(lo), hi=float(hi), n=int(n), p=float(p))
    pool["pb"] += list(t["prof20"] - t["bench20"]); pool["mp"] += list(t["measured"] - t["prof20"]); pool["mb"] += list(t["measured"] - t["bench20"]); pool["bn"] += list(t["bench20"] - t["nominal"]); pool["mn"] += list(t["measured"] - t["nominal"]); pool["dev"] += list(dd); OUT[key] = dict(o, title=title)
    print(f"{title:20s} n {len(dd):2d} | replay misses: nominal {miss['nominal']:5.1f}% benchmark+20% {miss['bench20']:5.1f}% measured {miss['measured']:5.1f}% | devices: nominal {dmiss['nominal']:5.1f}% measured {dmiss['measured']:5.1f}%"); print(f"      replay, same 20% margin: profiled - benchmark {fmt(t['prof20'] - t['bench20'])} (profiled misses {miss['prof20']:.1f}%) | measured (5% margin, forecast) - profiled+20% {fmt(t['measured'] - t['prof20'])}"); print(f"      replay: measured - benchmark {fmt(t['measured'] - t['bench20'])} | benchmark - nominal {fmt(t['bench20'] - t['nominal'])} | measured - nominal {fmt(t['measured'] - t['nominal'])} | devices: measured - nominal {fmt(dd)}")
if pool["mb"]:
    for k, nm in (("pb", "prof20-bench20"), ("mp", "measured-prof20"), ("mb", "measured-bench20"), ("bn", "bench20-nominal"), ("mn", "measured-nominal"), ("dev", "device_measured-nominal")): m, lo, hi, sd, n, p = ci(pool[k]); OUT.setdefault("pooled", {})[nm] = dict(mean=float(m), lo=float(lo), hi=float(hi), n=int(n), p=float(p)); print(f"pooled over {n} episodes (descriptive; testbeds differ between passes): {nm} {fmt(pool[k])}")
    ks = [k for k in OUT if k != "pooled"]
    for c in ("measured-bench20", "prof20-bench20", "measured-prof20"):
        adj = holm([OUT[k][c]["p"] for k in ks])
        for k, a in zip(ks, adj): OUT[k][c]["holm_p"] = float(a)
        print(f"Holm p, {c}, per experiment:", {k: round(float(a), 3) for k, a in zip(ks, adj)})
    adj = holm([OUT[k]["measured-bench20"]["p"] for k in ks])
    print("Holm p, measured - benchmark, per experiment:", {k: round(float(a), 3) for k, a in zip(ks, adj)})
json.dump(OUT, open(f"{H}/out/idle_split_summary.json", "w"), indent=1)
