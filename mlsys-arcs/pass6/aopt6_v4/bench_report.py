"""POST HOC second cost baseline (pass 6). Arms, all with the naive signal and the common decoder; only the completion-time estimate differs:
  nominal  payload size over the tier's median bandwidth; no compute time, no overheads, no margin (the paper's baseline since pass 1)
  bench    + compute time from a one-time per-device benchmark (measured CNN job) scaled by the multiply-accumulate ratio of the job
  bench20  bench with a fixed 20% deadline margin (not tuned)
  prof20   profiled cost table of the model, median bandwidth, 20% margin, no runtime observation; prof20L adds the observed load; prof20B uses the observed bandwidth
  measured profiled cost table for this model, load and bandwidth observation, AR(1) bandwidth forecast, 5% margin
Writes out/bench_summary.json and prints a table."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib6 import *
OUT = {}; ARM = dict(nominal="proxy@nominal", bench="proxy@bench", bench20="proxy@bench20", prof20="proxy@prof20", prof20L="proxy@prof20L", prof20B="proxy@prof20B", measured="proxy")
for reg, seeds, lab in (("ordinary", range(9800, 9820), "cnn"), ("fem_natural", range(9800, 9820), "fem"), ("n200k20_ordinary", range(10000, 10020), "n200k20"), ("cifarp_ordinary", range(10200, 10220), "resnet")):
    print("===", reg); R = {}
    for k, a in ARM.items():
        fs = [f"{H}/out/runs/heldout/{reg}__{fn(a)}__s{s}.json" for s in seeds]; fs = [f for f in fs if os.path.exists(f)]
        if len(fs) < len(seeds): print(f"   {k}: {len(fs)}/{len(seeds)} runs"); continue
        J = [json.load(open(f)) for f in fs]; R[k] = np.array([100 * j["auc"] for j in J]); miss = 100 * sum(j["sys"]["late"] for j in J) / sum(j["sys"]["attempts"] for j in J); wasted = 100 * np.mean([j["sys"]["wasted_share"] for j in J])
        OUT[f"{lab}|level|{k}"] = dict(taa=float(R[k].mean()), miss=float(miss), wasted=float(wasted)); print(f"   {k:9s} TAA {R[k].mean():6.2f} | miss rate {miss:5.1f}% | wasted bytes {wasted:5.1f}%")
    for a, b in (("measured", "nominal"), ("bench", "nominal"), ("bench20", "nominal"), ("measured", "bench"), ("measured", "bench20"), ("prof20", "bench20"), ("prof20L", "prof20"), ("prof20B", "prof20"), ("measured", "prof20"), ("measured", "prof20L"), ("measured", "prof20B")):
        if a in R and b in R: m, lo, hi, sd, n, p = ci(R[a] - R[b]); OUT[f"{lab}|{a}-{b}"] = dict(mean=float(m), lo=float(lo), hi=float(hi), n=int(n), p=float(p)); print(f"   {a:9s} - {b:9s} {fmt(R[a] - R[b])}")
    if all(f"{lab}|{k}" in OUT for k in ("measured-nominal", "measured-bench20")): OUT[f"{lab}|share_left_bench20"] = round(100 * OUT[f"{lab}|measured-bench20"]["mean"] / OUT[f"{lab}|measured-nominal"]["mean"])
for fam in ("measured-bench20", "measured-bench", "bench20-nominal"):          # Holm over the workloads, per contrast (as in the summary table)
    ks = [k for k in OUT if k.endswith("|" + fam)]
    if ks:
        adj = holm([OUT[k]["p"] for k in ks])
        for k, a in zip(ks, adj): OUT[k]["holm_p"] = float(a); OUT[k]["verdict"] = "helps" if OUT[k]["mean"] >= 1.0 and OUT[k]["lo"] > 0 else "hurts" if OUT[k]["hi"] < 0 else "no clear effect"
        print(f"Holm ({fam}, {len(ks)} workloads): " + ", ".join(f"{k.split('|')[0]} {OUT[k]['mean']:+.2f} p_adj {a:.4f} {OUT[k]['verdict']}" for k, a in zip(ks, adj)))
json.dump(OUT, open(f"{H}/out/bench_summary.json", "w"), indent=1)
