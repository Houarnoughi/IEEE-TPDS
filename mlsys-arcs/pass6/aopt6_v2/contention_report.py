"""POST HOC: replay of the four physical ResNet-18 pairs with the contention observed on the devices in the world, and a cost model with or
without a leave-one-pair-out download term. Per pair: mean over the redraws. Paired 95% t intervals over the 4 pairs. Writes out/contention_summary.json."""
import sys, os, json, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib6 import *
O = f"{H}/out/contention_replay"; OUT = {}; reps = sorted({int(f.split("_r")[-1][:-5]) for f in glob.glob(f"{O}/*.json")}); reps = [r for r in reps if all(os.path.exists(f"{O}/{a}_ep{e}_r{r}.json") for a in ("nominal", "measured", "measured_term") for e in range(4))]
R = {a: [[json.load(open(f"{O}/{a}_ep{e}_r{r}.json")) for r in reps] for e in range(4)] for a in ("nominal", "measured", "measured_term")}; print("redraws used:", reps)
taa = {a: np.array([np.mean([100 * j["auc"] for j in R[a][e]]) for e in range(4)]) for a in R}; miss = {a: np.array([100 * sum(j["late"] for j in R[a][e]) / sum(j["attempts"] for j in R[a][e]) for e in range(4)]) for a in R}
for a in R:
    att = sum(j["attempts"] for e in range(4) for j in R[a][e]); late = sum(j["late"] for e in range(4) for j in R[a][e]); p3 = [sum(j["per_device"]["pi3"][k] for e in range(4) for j in R[a][e]) for k in (0, 1)]
    OUT[f"level|{a}"] = dict(taa=float(taa[a].mean()), miss=100 * late / att, pi3_jobs=p3[0] / len(reps), pi3_late=p3[1] / len(reps)); print(f"   {a:14s} TAA {taa[a].mean():6.2f} | miss rate {100 * late / att:5.1f}% | Pi 3B+ jobs per replay {p3[0] / len(reps):.1f}, late {p3[1] / len(reps):.1f}")
OUT["a_world"] = [R["measured"][e][0]["a_world"] for e in range(4)]; OUT["a_model"] = [R["measured"][e][0]["a_model"] for e in range(4)]; print("   a_world per pair", [round(x, 2) for x in OUT["a_world"]], "| a_model (leave-one-pair-out)", [round(x, 2) for x in OUT["a_model"]])
for a, b in (("measured_term", "measured"), ("measured", "nominal"), ("measured_term", "nominal")):
    for k, d in (("taa", taa[a] - taa[b]), ("miss", miss[a] - miss[b])): m, lo, hi, sd, n, p = ci(d); OUT[f"{a}-{b}|{k}"] = dict(mean=float(m), lo=float(lo), hi=float(hi), n=int(n), p=float(p)); print(f"   {a} - {b}: {k} {fmt(d)}")
OUT["redraws"] = len(reps); json.dump(OUT, open(f"{H}/out/contention_summary.json", "w"), indent=1)
