"""POST HOC: sweep of the value discount q_INT4 of the smallest profile (default 0.70) in the naive greedy arm with measured costs, held-out pairs.
Reports the share of attempted... (successful) uploads per profile, TAA, and the contrast to the default. Writes out/q4_summary.json."""
import sys, os, json, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib6 import *
OUT = {"q_calibrated": json.load(open(f"{H}/out/q4_calibrated.json"))["q_calibrated"]}
for reg, seeds, lab in (("ordinary", range(9800, 9820), "cnn"), ("cifarp_ordinary", range(10200, 10220), "resnet")):
    qs = sorted({os.path.basename(f).split("__")[1][len("proxy_at_q4_"):] for f in glob.glob(f"{H}/out/runs/heldout/{reg}__proxy_at_q4_*__s*.json")}, key=float); R = {}; print("===", reg)
    for q in qs:
        fs = [f"{H}/out/runs/heldout/{reg}__proxy_at_q4_{q}__s{s}.json" for s in seeds]
        if not all(os.path.exists(f) for f in fs): print(f"   q4 = {q}: incomplete"); continue
        J = [json.load(open(f)) for f in fs]; pc = {p: sum(j["profile_counts"][p] for j in J) for p in ("FP32", "INT8", "INT4")}; tot = sum(pc.values()); R[q] = np.array([100 * j["auc"] for j in J])
        OUT[f"{lab}|{q}"] = dict(taa=float(R[q].mean()), share_int4=100 * pc["INT4"] / tot, share_int8=100 * pc["INT8"] / tot, share_fp32=100 * pc["FP32"] / tot, miss=100 * sum(j["sys"]["late"] for j in J) / sum(j["sys"]["attempts"] for j in J), rounds=float(np.mean([j["rounds"] for j in J])))
    for q in R:
        o = OUT[f"{lab}|{q}"]; d = R[q] - R["0.70"] if "0.70" in R else None; m = ci(d) if d is not None else None
        if m: o.update(vs_default=dict(mean=float(m[0]), lo=float(m[1]), hi=float(m[2])))
        print(f"   q4 = {q:5s}: INT4 {o['share_int4']:5.1f}% INT8 {o['share_int8']:5.1f}% FP32 {o['share_fp32']:5.1f}% | TAA {o['taa']:.2f} | rounds {o['rounds']:.1f} | miss {o['miss']:.1f}%" + (f" | TAA - default {fmt(d)}" if d is not None else ""))
    mixed = [q for q in R if 1.0 < OUT[f"{lab}|{q}"]["share_int4"] < 99.0]; allint4 = [q for q in R if OUT[f"{lab}|{q}"]["share_int4"] >= 99.0]
    OUT[f"{lab}|mixing"] = dict(mixed=mixed, all_int4_from=min(allint4, key=float) if allint4 else None, largest_q_not_all_int4=max([q for q in R if OUT[f"{lab}|{q}"]["share_int4"] < 99.0], key=float, default=None))
    print("   settings that mix profiles:", mixed or "none", "| INT4 only from q4 =", OUT[f"{lab}|mixing"]["all_int4_from"])
json.dump(OUT, open(f"{H}/out/q4_summary.json", "w"), indent=1)
