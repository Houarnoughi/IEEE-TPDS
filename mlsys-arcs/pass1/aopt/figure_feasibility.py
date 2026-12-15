"""Measured client/profile feasibility figure from the physical profiling (validation repetitions) and the cost table."""
import json, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); tab = json.load(open(f"{H}/out/cost_table.json")); val = json.load(open(f"{H}/out/deadline_validation.json"))["rows"]
E = ["ws_gpu", "ws_cpu", "pi5", "pi4", "pi3"]; P = ["FP32", "INT8", "INT4"]; C = {"FP32": "#4c72b0", "INT8": "#dd8452", "INT4": "#55a868"}; fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for j, p in enumerate(P):
    m = [next(r for r in val if r["endpoint"] == e and r["profile"] == p) for e in E]; x = np.arange(len(E)) + (j - 1) * 0.26
    ax[0].bar(x, [1e3 * r["observed_mean_s"] for r in m], 0.25, color=C[p], label=p, yerr=[[1e3 * (r["observed_mean_s"] - r["observed_min_s"]) for r in m], [1e3 * (r["observed_max_s"] - r["observed_mean_s"]) for r in m]], capsize=2)
    ax[0].scatter(x, [1e3 * tab["tiers"][e]["lan_completion_s"][p] for e in E], marker="_", color="k", zorder=3, s=90)
ax[0].set_xticks(range(len(E))); ax[0].set_xticklabels(E); ax[0].set_ylabel("end-to-end completion on LAN (ms)"); ax[0].set_title("(a) Measured completion: 30 validation runs each\n(bars: mean, whiskers: min-max, dash: calibration prediction)"); ax[0].legend()
bw = np.logspace(-1, 1.5, 200)
for e, ls in zip(E, ["-", "--", "-.", ":", (0, (1, 3))]):
    for p in P:
        T = tab["tiers"][e]; t = T["train_s"] + T["encode_s"][p] + T["fixed_s"] + 1.044 * 8 * tab["frame_bytes"][p] / (bw * 1e6); ax[1].plot(bw, t, color=C[p], ls=ls, lw=1.3, label=f"{e}" if p == "FP32" else None)
ax[1].axhline(2.0, color="r", lw=1); ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("uplink bandwidth (Mbps)"); ax[1].set_ylabel("predicted completion (s)"); ax[1].set_title("(b) Replay cost model: measured table + link model\n(red: 2 s deadline; colour = profile, line style = device)"); ax[1].legend(fontsize=7)
need = np.array([[1.044 * 8 * tab["frame_bytes"][p] / ((2.0 - tab["tiers"][e]["train_s"] - tab["tiers"][e]["encode_s"][p] - tab["tiers"][e]["fixed_s"]) * 1e6) for p in P] for e in E]); im = ax[2].imshow(need, cmap="viridis", aspect="auto")
ax[2].set_xticks(range(3)); ax[2].set_xticklabels(P); ax[2].set_yticks(range(5)); ax[2].set_yticklabels(E); ax[2].set_title("(c) Minimum bandwidth (Mbps) to meet a 2 s deadline\nat idle load, from the measured table")
for i in range(5):
    for j in range(3): ax[2].text(j, i, f"{need[i, j]:.2f}", ha="center", va="center", color="w")
plt.tight_layout(); plt.savefig(f"{H}/out/fig_feasibility.png", dpi=130); json.dump(dict(endpoints=E, profiles=P, min_bandwidth_mbps_for_2s=need.tolist()), open(f"{H}/out/fig_feasibility_data.json", "w")); print(np.round(need, 2))
