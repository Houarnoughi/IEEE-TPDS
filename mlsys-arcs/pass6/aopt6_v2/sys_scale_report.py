"""Systems metrics for the 200-client CNN and ResNet-18 held-out runs (from the stored run files; no new run) and time-to-accuracy curves.
Writes out/sys_scale.json: per workload and arm the metrics of sysmetrics() averaged over the 20 pairs, and mean accuracy on a time grid."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib6 import *
OUT = {}; ARMS = (("nominal", "proxy@nominal"), ("bench20", "proxy@bench20"), ("measured", "proxy"), ("cpsat", "cpsat:proxy"))
for reg, seeds, lab, T in (("ordinary", range(9800, 9820), "cnn", 120.0), ("n200k20_ordinary", range(10000, 10020), "n200k20", 120.0), ("cifarp_ordinary", range(10200, 10220), "resnet", 1200.0)):
    grid = np.linspace(0, T, 61)
    for k, a in ARMS:
        fs = [f"{H}/out/runs/heldout/{reg}__{fn(a)}__s{s}.json" for s in seeds]
        if not all(os.path.exists(f) for f in fs): continue
        J = [json.load(open(f)) for f in fs]; S = [j["sys"] for j in J]; g = lambda key: [s[key] for s in S if s.get(key) is not None]
        acc = []
        for j in J:
            c = j["curve"]; t = np.array([x[0] for x in c]); y = np.array([x[-1] for x in c]); acc.append([float(y[np.searchsorted(t, u, side="right") - 1]) if u >= t[0] else float(y[0]) for u in grid])
        acc = 100 * np.array(acc); tgt = S[0].get("target")
        OUT[f"{lab}|{k}"] = dict(n=len(J), taa=float(np.mean([100 * j["auc"] for j in J])), round_med=float(np.mean(g("round_s_median"))), round_p95=float(np.mean(g("round_s_p95"))), miss=100 * sum(s["late"] for s in S) / sum(s["attempts"] for s in S), wasted_pct=100 * float(np.mean(g("wasted_share"))), budget_pct=100 * float(np.mean(g("budget_use"))), sent_mb=float(np.mean([(s["bytes_ok"] + s["bytes_wasted"]) / 1e6 for s in S])), wasted_mb=float(np.mean([s["bytes_wasted"] / 1e6 for s in S])),
                                 ttt=float(np.mean(g("time_to_target_s"))) if g("time_to_target_s") else None, reached=len(g("time_to_target_s")), target=tgt, dec_med=float(np.mean(g("decision_ms_median"))), dec_p95=float(np.mean(g("decision_ms_p95"))), final=float(np.mean([100 * j["final_acc"] for j in J])), grid=[float(u) for u in grid], acc_mean=[float(v) for v in acc.mean(0)], acc_lo=[float(v) for v in np.quantile(acc, 0.25, 0)], acc_hi=[float(v) for v in np.quantile(acc, 0.75, 0)])
        o = OUT[f"{lab}|{k}"]; print(f"{lab:8s} {k:9s} TAA {o['taa']:6.2f} | round s med {o['round_med']:6.2f} p95 {o['round_p95']:6.2f} | miss {o['miss']:5.1f}% | sent {o['sent_mb']:7.1f} MB wasted {o['wasted_mb']:6.2f} MB ({o['wasted_pct']:.1f}%) | budget {o['budget_pct']:.0f}% | time to {100 * (tgt or 0):.0f}%: {o['ttt'] if o['ttt'] is None else round(o['ttt'], 1)} s ({o['reached']}/{o['n']}) | decision ms {o['dec_med']:.2f} / {o['dec_p95']:.2f}")
json.dump(OUT, open(f"{H}/out/sys_scale.json", "w"))
