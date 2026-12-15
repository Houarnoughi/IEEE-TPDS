"""Hardware run D (PHYSICAL_addendum_D_sig_tuned): Oort vs learned signal vs loss rule on the devices, 12 pairs. Primary: learned - Oort (TAA); rule - Oort reported as inconclusive if not significant (predicted power 0.05)."""
import sys, os, json, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{H}/aopt6_v6"); from lib6 import ci
T = json.load(open(f"{H}/manifests/PHYSICAL_addendum_D_sig_tuned.json")); X = T["experiments"]["sig_tuned"]; ARMS = dict(zip(("oort", "learned", "rule"), X["arms"])); f4 = lambda a: a.replace("+", "-").replace(":", "_").replace("@", "_at_"); N = len(X["episode_seeds"])
def load(kind, a):
    r = {}
    for e in range(N):
        f = f"{H}/out/phys/{kind}_sig_tuned_{f4(a)}_ep{e}.json"
        if os.path.exists(f): j = json.load(open(f)); r[e] = (100 * j["auc"], 100 * j["failures"] / max(1, j["failures"] + j["successes"]), 100 * j.get("final_acc", np.nan) if j.get("final_acc") is not None else np.nan)
    return r
D = {k: load("physical", a) for k, a in ARMS.items()}; R = {k: load("replay", a) for k, a in ARMS.items()}; OUT = dict(addendum=open(f"{H}/manifests/PHYSICAL_addendum_D_sig_tuned.sha256").read().split()[0], margin=T["margin_FROM_FREEZE"]["margin_pct"], arms={k: dict(episodes=len(v), taa=float(np.mean([x[0] for x in v.values()])), miss_pct=float(np.mean([x[1] for x in v.values()])), final=float(np.nanmean([x[2] for x in v.values()])), replay_taa=float(np.mean([x[0] for x in R[k].values()]))) for k, v in D.items()}, contrasts={})
for k in ARMS:                                     # replay minus devices per arm, paired by episode
    ee = [e for e in range(N) if e in D[k] and e in R[k]]; d = np.array([R[k][e][0] - D[k][e][0] for e in ee]); m, lo, hi, sd, n, p = ci(d); OUT["arms"][k]["replay_minus_device"] = dict(mean=float(m), lo=float(lo), hi=float(hi), p=float(p), pairs=len(ee))
ee = list(range(N)); d = np.array([np.mean([R[k][e][0] - D[k][e][0] for k in ARMS]) for e in ee]); m, lo, hi, sd, n, p = ci(d); OUT["replay_minus_device_all_arms"] = dict(mean=float(m), lo=float(lo), hi=float(hi), p=float(p), pairs=N)
for a, b, role in (("learned", "oort", "primary"), ("rule", "oort", "primary (predicted power 0.05)"), ("learned", "rule", "secondary")):
    ee = [e for e in range(N) if e in D[a] and e in D[b]]; d = np.array([D[a][e][0] - D[b][e][0] for e in ee]); m, lo, hi, sd, n, p = ci(d); dr = np.array([R[a][e][0] - R[b][e][0] for e in ee]); mr = float(dr.mean())
    OUT["contrasts"][f"{a}-{b}"] = dict(role=role, pairs=len(ee), mean=float(m), lo=float(lo), hi=float(hi), p=float(p), helps=bool(m >= 1.0 and lo > 0), replay_mean=mr, agreement=bool(np.sign(m) == np.sign(mr) and lo <= mr <= hi))
p1, p2 = OUT["contrasts"]["learned-oort"]["p"], OUT["contrasts"]["rule-oort"]["p"]; o = sorted([("learned-oort", p1), ("rule-oort", p2)], key=lambda x: x[1]); h1 = min(1, 2 * o[0][1]); h2 = max(h1, o[1][1]); OUT["contrasts"][o[0][0]]["p_holm"] = h1; OUT["contrasts"][o[1][0]]["p_holm"] = h2
c = OUT["contrasts"]["rule-oort"]; c["verdict"] = "helps" if c["helps"] and c["p_holm"] < 0.05 else ("inconclusive (not significant; predicted power 0.05)" if c["p_holm"] >= 0.05 else "significant")
json.dump(OUT, open(f"{H}/out/hwD_summary.json", "w"), indent=1); print(json.dumps(OUT, indent=1))
