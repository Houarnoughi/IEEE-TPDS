"""Analysis of the deadline-tight hardware check (manifests/PHYSICAL_tight_v1.json and its addenda). Endpoints as preregistered:
1 miss-rate reduction on devices (paired difference of per-episode miss rates, 95% t interval below zero = confirmed);
2 agreement with replay (per arm: replay miss rate of the same episodes inside the 95% t interval of the device per-episode miss rates);
secondary TAA gain (underpowered). Also: per-device misses, observed/predicted by load level, temperature and throttling per round.
Usage: tight_report.py [experiment] [armA] [armB]      default: tight_cost proxy proxy@nominal.   Writes out/tight_summary[_<armB>].json"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib6 import *
exp = sys.argv[1] if len(sys.argv) > 1 else "tight_cost"; A = sys.argv[2] if len(sys.argv) > 2 else "proxy"; B = sys.argv[3] if len(sys.argv) > 3 else "proxy@nominal"; f4 = lambda a: a.replace("+", "-").replace(":", "_").replace("@", "_at_")
M = {}; [M.update(json.load(open(f"{H}/manifests/{f}"))["experiments"]) for f in os.listdir(f"{H}/manifests") if (f.startswith("PHYSICAL_tight_v1") or f.startswith("PHYSICAL_addendum_")) and f.endswith(".json") and "experiments" in json.load(open(f"{H}/manifests/{f}"))]
S = {}; [S.update(json.load(open(f"{H}/manifests/{f}")).get("setups", {})) for f in os.listdir(f"{H}/manifests") if (f.startswith("PHYSICAL_tight_v1") or f.startswith("PHYSICAL_addendum_")) and f.endswith(".json")]
X = M[exp]; devs = S[X["setup"]]["devices"]; n = len(X["episode_seeds"]); OUT = dict(experiment=exp, arms=[A, B]); BO = ("pi5", "pi4", "pi3")
def load(kind, arm, pexp=None):
    J = []
    for e in range(n):
        f = f"{H}/out/phys/{kind}_{pexp or exp}_{f4(arm)}_ep{e}.json"
        if not os.path.exists(f): return None
        J.append(json.load(open(f)))
    return J
def stats(J):
    me = []; pd = {d: [0, 0] for d in devs}
    for j in J:
        a = l = 0
        for L in j["log"]:
            F = {tuple(x) for x in L["failed"]}
            for i, p in L["selected"]: d = devs[i % len(devs)]; a += 1; l += (i, p) in F; pd[d][0] += 1; pd[d][1] += (i, p) in F
        me.append(100 * l / max(a, 1))
    return np.array(me), pd, np.array([100 * j["auc"] for j in J])
src = X.get("partner_experiment")
D = {A: load("physical", A, src if X.get("partner_arm") == A else None), B: load("physical", B)}; R = {A: load("replay", A, src if X.get("partner_arm") == A else None), B: load("replay", B)}
if any(v is None for v in D.values()): print("device episodes incomplete:", {k: v is not None for k, v in D.items()}); sys.exit()
sd = {k: stats(v) for k, v in D.items()}; sr = {k: stats(v) for k, v in R.items() if v}
for k in (A, B):
    me, pd, taa = sd[k]; m, lo, hi, _, _, _ = ci(me); tot = sum(v[0] for v in pd.values()); late = sum(v[1] for v in pd.values()); o = dict(miss_pooled=100 * late / tot, miss_mean=float(m), miss_lo=float(lo), miss_hi=float(hi), taa=float(taa.mean()), per_device={d: f"{pd[d][1]}/{pd[d][0]}" for d in devs}, late=late, attempts=tot)
    if k in sr: rme, rpd, rtaa = sr[k]; rt = sum(v[0] for v in rpd.values()); rl = sum(v[1] for v in rpd.values()); o.update(replay_miss_pooled=100 * rl / rt, replay_miss_mean=float(rme.mean()), replay_taa=float(rtaa.mean()), agree=bool(lo <= rme.mean() <= hi))
    OUT[f"level|{k}"] = o; print(f"{k:16s} devices: miss {o['miss_pooled']:5.1f}% ({late}/{tot}); per-episode mean {m:5.1f}% [{lo:5.1f},{hi:5.1f}]; per device {o['per_device']}; TAA {o['taa']:.2f}" + (f" | replay: miss {o['replay_miss_pooled']:.1f}% (per-episode mean {o['replay_miss_mean']:.1f}%), TAA {o['replay_taa']:.2f} | replay inside device interval: {o['agree']}" if k in sr else ""))
dm = sd[A][0] - sd[B][0]; dt = sd[A][2] - sd[B][2]
for key, d in (("miss_reduction", dm), ("taa_gain", dt)): m, lo, hi, sdv, nn, p = ci(d); OUT[key] = dict(mean=float(m), lo=float(lo), hi=float(hi), n=int(nn), p=float(p)); print(f"{A} - {B}: {key} {fmt(d)}")
if all(k in sr for k in (A, B)):
    for key, d in (("replay_miss_reduction", sr[A][0] - sr[B][0]), ("replay_taa_gain", sr[A][2] - sr[B][2])): m, lo, hi, sdv, nn, p = ci(d); OUT[key] = dict(mean=float(m), lo=float(lo), hi=float(hi), n=int(nn)); print(f"   replay prediction: {key} {fmt(d)}")
OUT["endpoint1_confirmed"] = bool(OUT["miss_reduction"]["hi"] < 0); OUT["endpoint2_agree"] = bool(all(OUT[f"level|{k}"].get("agree") for k in (A, B))) if all(k in sr for k in (A, B)) else None
print("ENDPOINT 1 (miss-rate reduction, interval below zero):", OUT["endpoint1_confirmed"], "| ENDPOINT 2 (replay inside device interval, both arms):", OUT["endpoint2_agree"])
# heat and prediction error
rows = []; thr = {d: 0 for d in BO}; nr = 0; tmax = {d: 0.0 for d in BO}; ratios = {}
for k in (A, B):
    for j in D[k]:
        for L in j["log"]:
            nr += 1; tele = L.get("telemetry") or {}
            for d in BO:
                t = tele.get(d) or {}
                if "throttled" in t: thr[d] += (int(t["throttled"], 16) & 0xF) != 0; tmax[d] = max(tmax[d], t.get("temp_c", 0.0))
            for i, p in L["selected"]:
                d = devs[i % len(devs)]; c = (L.get("completions") or {}).get(str(i)); pr = (L.get("predicted") or {}).get(str(i))
                if d in BO and c is not None and pr: ratios.setdefault((d, (L.get("load_hogs") or {}).get(d, 0)), []).append(c / pr)
OUT["rounds"] = nr; OUT["throttled_rounds"] = thr; OUT["max_temp"] = tmax; OUT["obs_over_pred"] = {f"{d}|{h}": dict(n=len(v), ratio=float(np.mean(v))) for (d, h), v in sorted(ratios.items())}
print(f"rounds {nr}; rounds with an ACTIVE throttle flag at round start: {thr}; highest temperature at round start: {tmax}"); print("observed/predicted completion of on-time jobs by board and load level:", {k: (v['n'], round(v['ratio'], 2)) for k, v in OUT['obs_over_pred'].items()})
json.dump(OUT, open(f"{H}/out/tight_summary" + ("" if (exp, B) == ("tight_cost", "proxy@nominal") else f"_{exp}_{f4(B)}") + ".json", "w"), indent=1)
