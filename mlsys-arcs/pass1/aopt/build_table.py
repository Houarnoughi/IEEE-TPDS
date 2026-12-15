import json, glob, numpy as np, os, sys
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); tab = dict(tiers={}, frame_bytes={}, body_bytes={}, source="calibration profiling runs out/prof_cal_*.json (reps 0-11)"); dec = []
for f in sorted(glob.glob(f"{H}/out/prof_cal_*.json")):
    r = json.load(open(f)); e = r[0]["endpoint"]; g = lambda p, k: [a[k] for a in r if a["profile"] == p]
    tab["tiers"][e] = dict(train_s=float(np.mean([a["train_s"] for a in r])), train_sd=float(np.std([a["train_s"] for a in r], ddof=1)), encode_s={p: float(np.mean(g(p, "encode_s"))) for p in ("FP32", "INT8", "INT4")},
                           fixed_s=float(np.mean([a["completion_s"] - a["train_s"] - a["encode_s"] for a in r if a["profile"] == "INT4"])), lan_completion_s={p: float(np.mean(g(p, "completion_s"))) for p in ("FP32", "INT8", "INT4")},
                           lan_completion_sd={p: float(np.std(g(p, "completion_s"), ddof=1)) for p in ("FP32", "INT8", "INT4")}, rss_peak_mb=float(np.max([a["rss_peak_mb"] for a in r])), cuda_peak_mb=float(np.max([a["cuda_peak_mb"] for a in r])))
    for p in ("FP32", "INT8", "INT4"): tab["frame_bytes"][p] = int(np.median(g(p, "frame_bytes"))); tab["body_bytes"][p] = int(g(p, "body_bytes")[0])
    dec += [a["decode_accept_s"] for a in r]
tab["server_accept_s"] = float(np.mean(dec)); json.dump(tab, open(f"{H}/out/cost_table.json", "w"), indent=1); print(json.dumps({k: (round(v["train_s"], 3), round(v["fixed_s"], 3)) for k, v in tab["tiers"].items()}), tab["frame_bytes"])
