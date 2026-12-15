"""Held-out physical deadline validation. Cost model fitted on calibration repetitions (0-11) predicts end-to-end completion per
(endpoint, profile); validation repetitions (100-129, run later) are classified against deadlines placed near the prediction."""
import json, glob, os, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); tab = json.load(open(f"{H}/out/cost_table.json")); rows = []; out = []
for f in sorted(glob.glob(f"{H}/out/prof_val_*.json")): rows += json.load(open(f))
MULT = (0.90, 0.95, 1.00, 1.05, 1.10, 1.25)
print("endpoint profile | predicted ms | observed ms mean (min-max) | ratio | at deadline = m x predicted: on-time count of 30 for m in", MULT)
tot = {m: [0, 0, 0] for m in MULT}                      # false feasible (predicted on time, observed late), false infeasible, n
for e in ("ws_gpu", "ws_cpu", "pi5", "pi4", "pi3"):
    for p in ("FP32", "INT8", "INT4"):
        x = np.array([r["completion_s"] for r in rows if r["endpoint"] == e and r["profile"] == p]); pred = tab["tiers"][e]["lan_completion_s"][p]; on = [int((x <= m * pred).sum()) for m in MULT]
        for m, o in zip(MULT, on):
            pf = pred <= m * pred; tot[m][0] += (len(x) - o) if pf else 0; tot[m][1] += o if not pf else 0; tot[m][2] += len(x)
        out.append(dict(endpoint=e, profile=p, predicted_s=pred, observed_mean_s=float(x.mean()), observed_min_s=float(x.min()), observed_max_s=float(x.max()), n=len(x), on_time={str(m): o for m, o in zip(MULT, on)},
                        rss_peak_mb=max(r["rss_peak_mb"] for r in rows if r["endpoint"] == e), accepted=sum(r["accepted"] for r in rows if r["endpoint"] == e and r["profile"] == p)))
        print(f"{e:7s} {p} | {1e3*pred:7.1f} | {1e3*x.mean():7.1f} ({1e3*x.min():.0f}-{1e3*x.max():.0f}) | {x.mean()/pred:.3f} | {on}")
print("pooled over 15 endpoint-profile pairs (450 transfers per deadline multiplier): multiplier: false-feasible / false-infeasible")
for m in MULT: print(f"  m={m:.2f}: predicted {'feasible' if m >= 1 else 'infeasible'}; false feasible {tot[m][0]}/{tot[m][2]}, false infeasible {tot[m][1]}/{tot[m][2]}")
json.dump(dict(rows=out, pooled={str(m): dict(false_feasible=v[0], false_infeasible=v[1], n=v[2]) for m, v in tot.items()}), open(f"{H}/out/deadline_validation.json", "w"), indent=1)
