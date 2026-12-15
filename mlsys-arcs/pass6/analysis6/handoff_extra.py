"""Small exports requested by the paper session (R5, R7, R8), from existing files only: slow-tier participation with two separate measures
for both workloads, repeat-execution differences, run E status. Writes out/handoff_extra.json."""
import os, json, glob, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = f"{H}/out/runs"; OUT = {}
def part(pat):
    v = []
    for f in sorted(glob.glob(pat)):
        j = json.load(open(f)); p3 = [k for k, t in enumerate(j["tiers"]) if t == "pi3"]; ok = np.array(j["n_part"], float)[p3]; lt = np.array(j["n_fail"], float)[p3]; ro = max(j["rounds"], 1); sc = j.get("slow_classes") or []
        v.append([(ok + lt).sum(), ok.sum(), lt.sum(), 100 * np.mean((ok + lt) / ro), 100 * np.mean(ok / ro), 100 * np.mean([j["class_acc"][k] for k in sc]) if sc else np.nan, len(p3), ro])
    a = np.array(v); return dict(episodes=len(v), slow_tier_picks_per_episode_tier_total=float(a[:, 0].mean()), slow_tier_on_time_per_episode_tier_total=float(a[:, 1].mean()), late_share_of_selected_slow_jobs_pct=float(100 * a[:, 2].sum() / max(a[:, 0].sum(), 1)), picked_share_of_rounds_per_slow_client_pct=float(a[:, 3].mean()), on_time_share_of_rounds_per_slow_client_pct=float(a[:, 4].mean()), slow_class_acc=None if np.isnan(a[:, 5]).any() else float(a[:, 5].mean()), slow_clients=int(a[0, 6]), rounds_per_episode=float(a[:, 7].mean()))
for wl, reg, arms in (("cnn", "ordinary_tierskew", ("est_meas_5", "est_meas_50")), ("resnet", "cifarp_tierskew", ("est_meas_5", "est_meas_50"))):
    for a in arms: OUT[f"participation|{wl}|correlated|{a}"] = part(f"{R}/heldout_v5/{reg}__{a}__s*.json")
for wl, reg in (("cnn", "ordinary"), ("resnet", "cifarp_ordinary")): OUT[f"participation|{wl}|normal|est_meas_5"] = part(f"{R}/heldout_v5/{reg}__est_meas_5__s*.json")
# repeat executions: the two fixed-5% series (EST_v1 runs of 25 Nov; ANALYSIS_v1 section 6 runs with the sealed runner aopt6_v5)
ep = []; am = {}
for r in ("ordinary_L0", "ordinary", "ordinary_L20"):
    for a in ("est_meas_5", "est_pewma_5_a0.7"):
        d = []
        for s in range(9800, 9820):
            fo = next((f for f in (f"{R}/heldout/{r}__{a}__s{s}.json", f"{R}/heldout_ca/{r}__{a}__s{s}.json") if os.path.exists(f)), None); fn = next((f for f in (f"{R}/heldout_v5/{r}__{a}__s{s}.json", f"{R}/heldout_v5b/{r}__{a}__s{s}.json") if os.path.exists(f)), None)
            if fo and fn: d.append(100 * (json.load(open(fn))["auc"] - json.load(open(fo))["auc"]))
        ep += d; am[f"{r}|{a}"] = float(np.mean(d))
t = lambda d: 100 * json.load(open(f"{R}/{d}/ordinary__est_meas_5__s9800.json"))["auc"]
OUT["repeat"] = dict(episodes_compared=len(ep), episode_max_abs_diff=float(np.max(np.abs(ep))), episode_sd_diff=float(np.std(ep, ddof=1)), arm_mean_max_abs_diff=float(max(abs(v) for v in am.values())), arm_means=am, seed_check=dict(arm="est:meas:5 (measured estimator, 5% margin)", regime="ordinary (load 1)", seed=9800, frozen_series_sealed_runner_v5=t("heldout_v5"), re_execution_sealed_runner_v5=t("detcheck_aopt6_v5"), re_execution_earlier_runner_v3=t("detcheck_aopt6_v3"), est_v1_series_25_nov=t("heldout")), note="same seeds, regimes, arms; no setting differs; the cause of run-to-run variation was not traced further than 'separate executions' (GPU training is not bit-reproducible here)")
E = json.load(open(f"{H}/out/hwE_closure.json")); arms = {}
for e in E["completed_episodes"]: arms[e["arm"]] = arms.get(e["arm"], 0) + 1
OUT["run_e"] = dict(planned_seeds=E["planned_seeds"], planned_episodes=3 * E["planned_seeds"], completed_episodes=len(E["completed_episodes"]), completed_episodes_per_arm=arms, seeds_complete_in_all_arms=E["completed_seeds"], interrupted_episodes=1, stop_rule="a board did not answer (RPi 4B): stop and report the pairs completed (failure rule of the addendum)", restoration=dict(pi5="verified 2026-11-26", pi3="verified 2026-11-26", pi4="verified 2026-11-27 12:52 +04 after a power cycle: reachable; no load processes; qdisc, governor and sysctl match the saved state; power save on"), restoration_verified_all_boards=True)
json.dump(OUT, open(f"{H}/out/handoff_extra.json", "w"), indent=1)
for k, v in OUT.items(): print(k, json.dumps(v)[:420])
