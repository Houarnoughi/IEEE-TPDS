"""Held-out physical deadline validation on shaped links. Model and margin come from calibration runs only; validation repetitions (100-111)
were run in separate sessions. Deadlines are placed near each configuration's prediction and at the two frozen regime deadlines."""
import json, glob, os, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); tab = json.load(open(f"{H}/out/cost_table2.json")); margin = json.load(open(f"{H}/out/margin.json"))["margin"]; rows = []
for f in sorted(glob.glob(f"{H}/out/prof2_val_*.json")): rows += json.load(open(f))["rows"]
def pred(r, rate=None):
    d = tab[r["model"]]["tiers"][r["endpoint"]]; rate = r["rate_mbps"] if rate is None else rate; return d["train_s"] + d["encode_s"][r["profile"]] + d["fixed_s"] + (d["link_ratio"] * 8.0 * r["frame_bytes"] / (rate * 1e6) if rate else 0.0)
sh = [r for r in rows if r["rate_mbps"] is not None]; un = [r for r in rows if r["rate_mbps"] is None]; out = dict(margin=margin, n_shaped=len(sh), n_unshaped=len(un), near_deadline={}, regime_deadline={}, per_config=[])
ratio = np.array([r["completion_s"] / pred(r) for r in sh]); print(f"shaped validation runs: {len(sh)} (Pi 5 and Pi 3; 1, 2, 4 Mbps; both workloads; 3 profiles); observed/predicted: mean {ratio.mean():.3f}, sd {ratio.std():.3f}, 5th-95th pct {np.quantile(ratio,.05):.3f}-{np.quantile(ratio,.95):.3f}, max {ratio.max():.3f}")
print("deadline placed at m x prediction (shaped runs): controller without margin | controller with frozen margin %.2f" % margin)
for m in (0.90, 0.95, 1.00, 1.02, 1.05, 1.10, 1.20):
    res = {}
    for lab, mg in (("no_margin", 0.0), ("frozen_margin", margin)):
        ff = fi = pf = pi = 0
        for r in sh:
            D = m * pred(r); feas = pred(r) * (1 + mg) <= D; ok = r["completion_s"] <= D; pf += feas; pi += (not feas); ff += feas and not ok; fi += (not feas) and ok
        res[lab] = dict(predicted_feasible=pf, false_feasible=ff, predicted_infeasible=pi, false_infeasible=fi)
    out["near_deadline"][str(m)] = res; a, b = res["no_margin"], res["frozen_margin"]
    print(f"  m={m:.2f}: no margin: false feasible {a['false_feasible']}/{a['predicted_feasible']}, false infeasible {a['false_infeasible']}/{a['predicted_infeasible']} | margin: false feasible {b['false_feasible']}/{b['predicted_feasible']}, false infeasible {b['false_infeasible']}/{b['predicted_infeasible']}")
for model, D in (("cnn", 4.0), ("mlp", 2.0)):
    x = [r for r in sh if r["model"] == model]; res = {}
    for lab, mg in (("no_margin", 0.0), ("frozen_margin", margin)):
        feas = np.array([pred(r) * (1 + mg) <= D for r in x]); ok = np.array([r["completion_s"] <= D for r in x]); res[lab] = dict(n=len(x), predicted_feasible=int(feas.sum()), false_feasible=int((feas & ~ok).sum()), predicted_infeasible=int((~feas).sum()), false_infeasible=int((~feas & ok).sum()))
    out["regime_deadline"][model] = res; print(f"frozen regime deadline {D} s, {model}: {res}")
for e in ("pi5", "pi3"):
    for model in ("cnn", "mlp"):
        for p in ("FP32", "INT8", "INT4"):
            for rate in (1.0, 2.0, 4.0):
                x = [r for r in sh if r["endpoint"] == e and r["model"] == model and r["profile"] == p and r["rate_mbps"] == rate]
                if x: out["per_config"].append(dict(endpoint=e, model=model, profile=p, rate_mbps=rate, n=len(x), predicted_s=pred(x[0]), observed_mean_s=float(np.mean([r["completion_s"] for r in x])), observed_max_s=float(np.max([r["completion_s"] for r in x])), train_share=float(np.mean([r["train_s"] / r["completion_s"] for r in x]))))
ru = np.array([r["completion_s"] / pred(r) for r in un]); print(f"unshaped validation runs (5 endpoints): {len(un)}; observed/predicted mean {ru.mean():.3f}, 5th-95th pct {np.quantile(ru,.05):.3f}-{np.quantile(ru,.95):.3f}")
print("compute share of completion (train time / completion), shaped validation, mean by workload and endpoint:")
for model in ("mlp", "cnn"): print("  ", model, {e: {str(rate): round(float(np.mean([c["train_share"] for c in out["per_config"] if c["endpoint"] == e and c["model"] == model and c["rate_mbps"] == rate])), 2) for rate in (1.0, 2.0, 4.0)} for e in ("pi5", "pi3")})
json.dump(out, open(f"{H}/out/deadline_validation2.json", "w"), indent=1)
