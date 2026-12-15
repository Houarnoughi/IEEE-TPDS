"""POST HOC: speed-data correlation study (manifests/SKEW_v1.json) and coverage-floor arms. Held-out pairs 9800-9819.
Regimes: ordinary_tierskew (two classes held mostly by the RPi 3B+ class; assumed load) and ordinary_tierskew_L0 (no load); for the coverage
floor also the normal partition (ordinary). Per arm: TAA, final accuracy, accuracy on the two slow-tier classes, worst-class accuracy,
share of clients and data never selected, share of selections on the RPi 3B+ class. Contrasts against measured 5%: paired 95% t, Holm over the
arms per metric. Writes out/skew_summary.json."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "aopt6_v3")); from lib6 import *
M = json.load(open(f"{H}/manifests/SKEW_v1.json")); ARMS = dict(M["arms"]); T = json.load(open(f"{H}/manifests/EST_v1_cnn.json"))["tuned_margin"]["meas"]
for n in (5, 10, 20, 40): ARMS[f"coverage_floor_{n}"] = f"est:meas:{T}:cf{n}"
seeds = range(9800, 9820); OUT = dict(arms=ARMS, retuned=M["development"]["retuned_margin"])
def get(reg, a):
    fs = [f"{H}/out/runs/heldout/{reg}__{fn(a)}__s{s}.json" for s in seeds]
    if not all(os.path.exists(f) for f in fs): return None
    J = [json.load(open(f)) for f in fs]
    if not all("class_acc" in j for j in J):
        fc = [f"{H}/out/runs/heldout_ca/{reg}__{fn(a)}__s{s}.json" for s in seeds]
        if not all(os.path.exists(f) for f in fc): return None
        J = [json.load(open(f)) for f in fc]
    r = dict(taa=np.array([100 * j["auc"] for j in J]), final=np.array([100 * j["final_acc"] for j in J]), worst=np.array([100 * min(c for c in j["class_acc"] if c is not None) for j in J]))
    r["slow"] = np.array([100 * np.mean([j["class_acc"][k] for k in j["slow_classes"]]) for j in J]) if J[0].get("slow_classes") else None
    x = [np.array(j["n_part"]) + np.array(j["n_fail"]) for j in J]; r["never_c"] = float(np.mean([100 * (v == 0).mean() for v in x])); r["never_d"] = float(np.mean([100 * np.array(j["n_samples"], float)[v == 0].sum() / np.sum(j["n_samples"]) for j, v in zip(J, x)])); r["pi3"] = float(np.mean([100 * v[[k for k, t in enumerate(j["tiers"]) if t == "pi3"]].sum() / max(v.sum(), 1) for j, v in zip(J, x)])); r["miss"] = 100 * sum(j["sys"]["late"] for j in J) / sum(j["sys"]["attempts"] for j in J); r["rounds"] = float(np.mean([j["rounds"] for j in J])); return r
for reg in ("ordinary_tierskew", "ordinary_tierskew_L0", "ordinary"):
    R = {k: get(reg, a) for k, a in ARMS.items()}; R = {k: v for k, v in R.items() if v}
    if "measured_5" not in R: print(f"=== {reg}: baseline missing ({sorted(R)})"); continue
    print(f"=== {reg}"); b = R["measured_5"]; mets = ("taa", "final", "worst") + (("slow",) if b["slow"] is not None else ()); ps = {m: [] for m in mets}; ks = {m: [] for m in mets}
    for k, r in R.items():
        o = dict(arm=ARMS[k], taa=float(r["taa"].mean()), final=float(r["final"].mean()), worst=float(r["worst"].mean()), slow=float(r["slow"].mean()) if r["slow"] is not None else None, never_clients=r["never_c"], never_data=r["never_d"], pi3_share=r["pi3"], miss=r["miss"], rounds=r["rounds"]); OUT[f"{reg}|{k}"] = o
        line = f"   {k:26s} {ARMS[k]:22s} TAA {o['taa']:6.2f} | final {o['final']:5.1f} | " + (f"slow-tier classes {o['slow']:5.1f} | " if o["slow"] is not None else "") + f"worst class {o['worst']:5.1f} | never selected {o['never_clients']:3.0f}% clients {o['never_data']:3.0f}% data | RPi 3B+ share {o['pi3_share']:3.0f}% | miss {o['miss']:4.1f}% | rounds {o['rounds']:.0f}"
        if k != "measured_5":
            for m in mets: c = ci(r[m] - b[m]); OUT[f"{reg}|{k}-measured_5|{m}"] = dict(mean=float(c[0]), lo=float(c[1]), hi=float(c[2]), p=float(c[5])); ps[m].append(c[5]); ks[m].append(f"{reg}|{k}-measured_5|{m}")
            line += " || vs measured 5%: " + ", ".join(f"{m} {OUT[f'{reg}|{k}-measured_5|{m}']['mean']:+.2f} [{OUT[f'{reg}|{k}-measured_5|{m}']['lo']:+.2f},{OUT[f'{reg}|{k}-measured_5|{m}']['hi']:+.2f}]" for m in mets)
        print(line)
    for m in mets:
        for kk, a in zip(ks[m], holm(ps[m])): OUT[kk]["holm_p"] = float(a)
json.dump(OUT, open(f"{H}/out/skew_summary.json", "w"), indent=1)
