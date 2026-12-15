"""Pass-6 physical analysis (manifests/PHYSICAL_v1.json): each preregistered contrast with its replay twin; contention A/B; without the Pi 4; host load and
server-host client timing; post hoc governor and quiet checks if their files exist. TAA = time-averaged accuracy ('auc' field)."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib6 import *
M = json.load(open(f"{H}/manifests/PHYSICAL_v1.json")); X = dict(M["experiments"]); OUT = {}
X["ond_cost"] = dict(X["ctl_cost"], episode_seeds=X["ctl_cost"]["episode_seeds"][:6])
for k in ("cost", "signal", "skew"): X[f"quiet_{k}"] = dict(X[f"ctl_{k}"])
for nm in ("np3_quiet", "np3_load"): X[f"{nm}_cost"] = dict(X["ctl_cost"], episode_seeds=X["ctl_cost"]["episode_seeds"][:8])
fname = lambda a: a.replace("+", "-").replace(":", "_").replace("@", "_at_")
def L(kind, exp, arm): return {e: json.load(open(f)) for e in range(len(X[exp]["episode_seeds"])) for f in [f"{H}/out/phys/{kind}_{exp}_{fname(arm)}_ep{e}.json"] if os.path.exists(f)}
def con(kind, exp, a, b, key="auc", sc=100.0, eps=None): A, B = L(kind, exp, a), L(kind, exp, b); es = [e for e in (eps or A) if e in A and e in B]; return np.array([sc * (A[e][key] - B[e][key]) for e in es])
def ratios(exp, arms):
    by = {}
    for a in arms:
        for r in L("physical", exp, a).values():
            D = r["devices"]
            for g in r["log"]:
                for i, c in g["completions"].items():
                    if c is not None: by.setdefault(D[int(i) % len(D)], []).append((c, g["predicted"][i]))
    return {d: dict(n=len(v), ratio=float(np.mean([x / y for x, y in v])), obs=float(np.mean([x for x, _ in v])), pred=float(np.mean([y for _, y in v]))) for d, v in by.items()}
def host(exp, arms): v = [r["host"] for a in arms for r in L("physical", exp, a).values()]; return dict(load=float(np.mean([h["loadavg_mean"] for h in v])), pinned_cpu_util=float(np.mean([np.mean([h["cpu_util"][c] for c in ("2", "3", "6", "7")]) for h in v])), other_cpu_util=float(np.mean([np.mean([h["cpu_util"][c] for c in ("0", "1", "4", "5")]) for h in v]))) if v else {}
print("=== Pass-6 physical contrasts (TAA pp) and replay of the same episodes")
for exp in ("ctl_cost", "cont_cost", "nopi4_cost", "ctl_signal", "ctl_skew", "cifar_cost", "ond_cost", "np3_quiet_cost", "np3_load_cost"):
    arms = X[exp]["arms"]; n = {a: len(L("physical", exp, a)) for a in arms}
    if not any(n.values()): continue
    print(f"--- {exp} (regime {X[exp]['regime']}; episodes done {n})")
    for k in ("physical", "replay"):
        for a in arms:
            v = list(L(k, exp, a).values())
            if v: print(f"   {k:8s} {a:18s} n {len(v):2d}: TAA {100*np.mean([r['auc'] for r in v]):.2f} final {100*np.mean([r['final_acc'] for r in v]):.1f} failures {np.mean([r['failures'] for r in v]):.1f} successes {np.mean([r['successes'] for r in v]):.0f} rounds {np.mean([r['rounds'] for r in v]):.1f} bad {np.mean([r['bad_share_of_successes'] for r in v]):.2f}")
    pairs = [(arms[0], arms[-1])] + ([(arms[1], arms[2]), (arms[0], arms[1])] if len(arms) == 3 else [])
    for a, b in pairs:
        p, r = con("physical", exp, a, b), con("replay", exp, a, b)
        if len(p) > 1:
            m, lo, hi, *_ = ci(p); agree = (np.sign(m) == np.sign(r.mean())) and (lo <= r.mean() <= hi) if len(r) else None; print(f"   {a} - {b}: physical {fmt(p)} pos {(p>0).sum()}/{len(p)} | replay {fmt(r)} | agree: {agree} | failures physical {fmt(con('physical', exp, a, b, 'failures', 1.0))}")
            OUT[f"{exp}|{a}-{b}"] = dict(phys=float(m), lo=float(lo), hi=float(hi), n=len(p), pos=int((p > 0).sum()), replay=float(r.mean()) if len(r) else None, rlo=float(ci(r)[1]) if len(r) > 1 else None, rhi=float(ci(r)[2]) if len(r) > 1 else None, agree=None if agree is None else bool(agree))
    for a in arms:
        P, R = L("physical", exp, a), L("replay", exp, a); es = [e for e in P if e in R]
        if len(es) > 1: d = [100 * (P[e]["auc"] - R[e]["auc"]) for e in es]; print(f"   physical - replay TAA, {a:18s}: {fmt(d)}"); OUT[f"{exp}|level|{a}"] = dict(mean=float(np.mean(d)), lo=float(ci(d)[1]), hi=float(ci(d)[2]))
    rt = ratios(exp, arms); hs = host(exp, arms); print("   observed/predicted completion:", {d: f"{v['ratio']:.2f} (obs {v['obs']:.2f}s, n {v['n']})" for d, v in rt.items()}); print("   host:", {k: round(v, 2) for k, v in hs.items()}); OUT[f"{exp}|ratios"] = rt; OUT[f"{exp}|host"] = hs
    am = [g["server_apply_ms"] for a in arms for r in L("physical", exp, a).values() for g in r["log"] if g.get("server_apply_ms") is not None]
    if am: print(f"   server aggregation+scoring per round: median {np.median(am):.0f} ms, p95 {np.quantile(am, 0.95):.0f} ms (n {len(am)})"); OUT[f"{exp}|apply_ms"] = dict(median=float(np.median(am)), p95=float(np.quantile(am, 0.95)), n=len(am))
def ab(name, e1, e0, eps):
    a, b = X[e1]["arms"][0], X[e1]["arms"][-1]; c1, c0 = con("physical", e1, a, b, eps=eps), con("physical", e0, a, b, eps=eps)
    if len(c1) < 2 or len(c1) != len(c0): return
    print(f"=== {name}: {e1} versus {e0} on the same seeds (physical)"); print(f"   contrast {a}-{b}: {e1} {fmt(c1)} | {e0} {fmt(c0)} | difference {fmt(c1 - c0)}"); OUT[f"AB|{name}|contrast"] = dict(a=float(c1.mean()), b=float(c0.mean()), diff=float((c1 - c0).mean()), lo=float(ci(c1 - c0)[1]), hi=float(ci(c1 - c0)[2]))
    for arm in (a, b):
        A, B = L("physical", e1, arm), L("physical", e0, arm); es = [e for e in eps if e in A and e in B]; d = [100 * (A[e]["auc"] - B[e]["auc"]) for e in es]; f = [A[e]["failures"] - B[e]["failures"] for e in es]; print(f"   level {arm}: TAA {fmt(d)} | failures {fmt(f)}"); OUT[f"AB|{name}|level|{arm}"] = dict(taa=float(np.mean(d)), lo=float(ci(d)[1]), hi=float(ci(d)[2]), failures=float(np.mean(f)))
    r1, r0 = ratios(e1, X[e1]["arms"]), ratios(e0, X[e0]["arms"]); print("   observed completion (s) per device:", {d: f"{r1[d]['obs']:.3f} vs {r0[d]['obs']:.3f} ({100*(r1[d]['obs']/r0[d]['obs']-1):+.0f}%)" for d in r1 if d in r0}); OUT[f"AB|{name}|obs"] = {d: dict(a=r1[d]["obs"], b=r0[d]["obs"]) for d in r1 if d in r0}
ab("contention", "cont_cost", "ctl_cost", range(8)); ab("without Pi 4", "nopi4_cost", "ctl_cost", range(8)); ab("governor ondemand", "ond_cost", "ctl_cost", range(6)); ab("replay load", "np3_load_cost", "np3_quiet_cost", range(8))
json.dump(OUT, open(f"{H}/out/summaryE.json", "w"), indent=1)
