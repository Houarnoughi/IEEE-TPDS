"""Pass-2 measured cost table and frozen deadline margin, from CALIBRATION profiling only (out/prof2_cal_*.json, reps 0-7).
Per workload and tier: train time, encode time per profile, and a link model fitted on shaped-link runs:
    completion - train - encode = fixed + link_ratio * 8 * frame_bytes / rate
For tiers that could not be shaped (workstation, Pi 4) the link ratio is the mean of the shaped tiers and `fixed` is the unshaped residual.
Margin rule (documented, development data only): the smallest m in the grid such that at most 5% of shaped calibration runs finish later than
prediction * (1 + m)."""
import json, glob, os, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); rows = []
for f in sorted(glob.glob(f"{H}/out/prof2_cal_*.json")): rows += json.load(open(f))["rows"]
tab = {}; pred_err = []
for model in ("mlp", "cnn"):
    T = dict(tiers={}, frame_bytes={}, body_bytes={}); R = [r for r in rows if r["model"] == model]
    for p in ("FP32", "INT8", "INT4"): T["frame_bytes"][p] = int(np.median([r["frame_bytes"] for r in R if r["profile"] == p])); T["body_bytes"][p] = int([r["body_bytes"] for r in R if r["profile"] == p][0])
    ratios = {}
    for e in sorted({r["endpoint"] for r in R}):
        x = [r for r in R if r["endpoint"] == e]; d = dict(train_s=float(np.mean([r["train_s"] for r in x])), train_sd=float(np.std([r["train_s"] for r in x], ddof=1)), encode_s={p: float(np.mean([r["encode_s"] for r in x if r["profile"] == p])) for p in ("FP32", "INT8", "INT4")}, rss_peak_mb=float(max(r["rss_peak_mb"] for r in x)))
        sh = [r for r in x if r["rate_mbps"] is not None]
        if sh:
            A = np.array([[1.0, 8.0 * r["frame_bytes"] / (r["rate_mbps"] * 1e6)] for r in sh]); y = np.array([r["completion_s"] - r["train_s"] - r["encode_s"] for r in sh]); (c, k), *_ = np.linalg.lstsq(A, y, rcond=None); d["fixed_s"] = float(c); d["link_ratio"] = float(k); d["link_fit"] = "shaped calibration runs"; ratios[e] = float(k)
        else: d["fixed_s"] = float(np.mean([r["completion_s"] - r["train_s"] - r["encode_s"] for r in x if r["profile"] == "INT4"])); d["link_fit"] = "not shaped: ratio borrowed"
        T["tiers"][e] = d
    for e, d in T["tiers"].items():
        if "link_ratio" not in d: d["link_ratio"] = float(np.mean(list(ratios.values()))) if ratios else 1.044
    T["server_accept_s"] = float(np.mean([r["decode_accept_s"] for r in R])); tab[model] = T
    for r in R:
        if r["rate_mbps"] is not None:
            d = T["tiers"][r["endpoint"]]; pred = d["train_s"] + d["encode_s"][r["profile"]] + d["fixed_s"] + d["link_ratio"] * 8.0 * r["frame_bytes"] / (r["rate_mbps"] * 1e6); pred_err.append(r["completion_s"] / pred)
pred_err = np.array(pred_err); grid = [0.0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30]; late = {m: float(np.mean(pred_err > 1 + m)) for m in grid}; margin = next((m for m in grid if late[m] <= 0.05), grid[-1])
json.dump(tab, open(f"{H}/out/cost_table2.json", "w"), indent=1); json.dump(dict(margin=margin, rule="smallest grid value with <= 5% of shaped calibration runs later than prediction*(1+m)", late_share_by_margin=late, n_shaped_calibration_runs=int(len(pred_err)),
                                                                                 ratio_observed_over_predicted=dict(mean=float(pred_err.mean()), p95=float(np.quantile(pred_err, .95)), max=float(pred_err.max()))), open(f"{H}/out/margin.json", "w"), indent=1)
for m in ("mlp", "cnn"): print(m, {e: (round(d["train_s"], 3), round(d["fixed_s"], 3), round(d["link_ratio"], 3)) for e, d in tab[m]["tiers"].items()}, tab[m]["frame_bytes"])
print("margin", margin, late, "n", len(pred_err))
