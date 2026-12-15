"""CPU-only, from existing logs (no new episodes). (1) L3 mechanism: per held-out CNN arm and partition, participation of the slow tier and final
accuracy on slow-tier classes vs the other classes. (2) Fig. 1b: RPi 3B+ jobs admitted by the benchmark estimator under injected load (devices).
Reads only arms whose held-out results are already reported, plus any arm passed with --arms (after the addendum freeze)."""
import sys, os, json, glob, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{H}/aopt6_v5"); from lib6 import ci
fn = lambda s: s.replace("+", "-").replace(":", "_").replace("@", "_at_"); S = json.load(open(f"{H}/manifests/SELECT_v1_cnn.json")); seeds = range(9800, 9820); PARTS = dict(normal=("ordinary_L0", "ordinary", "ordinary_L20"), correlated=("ordinary_tierskew",))
ARMS = ["est:meas:5", "est:nom:5"] + [a for v in S["selected"].values() for a in (v["constrained"], v["unconstrained"]) if a] + [f"{b}{r}" for b in ("est:meas:50:pq", "est:meas:5:dp4:pq") for r in ("0.25", "0.5", "1")] + ["est:meas:5:dp4"]; ARMS = list(dict.fromkeys(ARMS))
def load(a, r, s):
    f = next((x for x in (f"{H}/out/runs/heldout_v5/{r}__{fn(a)}__s{s}.json", f"{H}/out/runs/heldout_v5b/{r}__{fn(a)}__s{s}.json") if os.path.exists(x)), None); return json.load(open(f)) if f else None
OUT = {}; CSV = ["arm,partition,seeds,slow_client_ontime_share_pct,slow_client_picked_share_pct,slow_tier_job_share_pct,slow_tier_data_share_pct,slow_clients_never_on_time_pct,taa,final_acc,slow_class_acc,other_class_acc,worst3_class_acc"]
for a in ARMS:
    for pn, regs in PARTS.items():
        rows = []
        for s in seeds:
            J = [load(a, r, s) for r in regs]
            if any(j is None for j in J): continue
            v = []
            for j in J:
                p3 = [k for k, t in enumerate(j["tiers"]) if t == "pi3"]; ok = np.array(j["n_part"], float); late = np.array(j["n_fail"], float); R = max(j["rounds"], 1); n = np.array(j["n_samples"], float); ca = j["class_acc"]; sc = j.get("slow_classes") or []
                v.append([100 * np.mean(ok[p3] / R), 100 * np.mean((ok[p3] + late[p3]) / R), 100 * (ok[p3] + late[p3]).sum() / max((ok + late).sum(), 1), 100 * n[p3].sum() / n.sum(), 100 * np.mean(ok[p3] == 0), 100 * j["auc"], 100 * j["final_acc"], 100 * np.mean([ca[k] for k in sc]) if sc else np.nan, 100 * np.mean([c for k, c in enumerate(ca) if k not in sc and c is not None]), 100 * np.mean(sorted(c for c in ca if c is not None)[:3])])
            rows.append(np.mean(v, 0))
        if len(rows) < 20: continue
        m = np.mean(rows, 0); OUT[f"{a}|{pn}"] = dict(seeds=len(rows), ontime_share=float(m[0]), picked_share=float(m[1]), job_share=float(m[2]), data_share=float(m[3]), never_on_time=float(m[4]), taa=float(m[5]), final=float(m[6]), slow_class=None if np.isnan(m[7]) else float(m[7]), other_class=float(m[8]), worst3=float(m[9]))
        CSV.append(f"{a},{pn},{len(rows)}," + ",".join("" if np.isnan(x) else f"{x:.2f}" for x in m))
# association across arms (correlated partition): slow-class accuracy against the on-time share of slow clients
X = [(v["ontime_share"], v["slow_class"], v["other_class"]) for k, v in OUT.items() if k.endswith("|correlated")]
if len(X) > 3: x = np.array(X); OUT["_assoc"] = dict(arms=len(X), r_slow=float(np.corrcoef(x[:, 0], x[:, 1])[0, 1]), r_other=float(np.corrcoef(x[:, 0], x[:, 2])[0, 1]), slope_slow_pts_per_pt=float(np.polyfit(x[:, 0], x[:, 1], 1)[0]), other_min=float(x[:, 2].min()), other_max=float(x[:, 2].max()), slow_min=float(x[:, 1].min()), slow_max=float(x[:, 1].max()))
# ---- paired 5% vs 50% margin comparison (measured estimator), slow-tier classes and other classes, per partition
def percls(a, regs):
    out = []
    for s in seeds:
        v = []
        for r in regs:
            j = load(a, r, s); ca = j["class_acc"]; sc = j.get("slow_classes") or []; v.append([100 * np.mean([ca[k] for k in sc]) if sc else np.nan, 100 * np.mean([c for k, c in enumerate(ca) if k not in sc and c is not None])])
        out.append(np.mean(v, 0))
    return np.array(out)
for pn, regs in PARTS.items():
    d = percls("est:meas:50", regs) - percls("est:meas:5", regs); r_ = {}
    for i, nm in enumerate(("slow_class", "other_class")):
        if not np.isnan(d[:, i]).any(): m, lo, hi, sd, n, p_ = ci(d[:, i]); r_[nm] = dict(mean=float(m), lo=float(lo), hi=float(hi), pairs=int(n))
    OUT[f"_margin50_minus_5|{pn}"] = r_
# ---- Fig. 1b: RPi 3B+ ResNet-18 jobs admitted by the benchmark estimator under injected load (devices). OBSERVED: admission, deadline outcome
# (the server's failed list: upload not complete at the 105 s deadline), completion time where the server logged one. MODEL-ASSISTED: time of late
# jobs without a logged completion (calibrated model's expected completion) and the split of the gap into load and other.
cal = json.load(open(f"{H}/out/phys_cal_tight_d105_s2.json")); T0 = cal["train_s"]["pi3"]; BENCH_TRAIN = 53.1; UP_NOM = 8.0 * 5583219 / 4.0e6; BP = BENCH_TRAIN + UP_NOM; DL = 105.0
F = ["source,arm,episode,seed,round,client,load_processes,load_factor,benchmark_predicted_s,outcome_observed,completion_observed_s,time_used_s,time_basis,gap_s,load_explained_model_s,other_model_s"]; jobs = {}; PROV = []
for exp, arm in (("tight_bench", "proxy_at_bench20"), ("tight3", "est_bench_5")):
    for ep in range(8):
        f = f"{H}/out/phys/physical_{exp}_{arm}_ep{ep}.json"
        if not os.path.exists(f) or exp == "tight3": continue          # run E was closed as incomplete (one seed): not used, not pooled (user decision 2026-11-27)
        j = json.load(open(f)); devs = j["devices"]; e = dict(adm=0, late=0, late_logged=[], ontime=0)
        for rec in j["log"]:
            failed = [c for c, _ in rec["failed"]]
            for cid, _ in rec["selected"]:
                if devs[int(cid) % len(devs)] != "pi3": continue
                act = rec["completions"].get(str(cid)); me = rec["predicted"].get(str(cid)); lf = rec["load_factor"]["pi3"]; le = (lf - 1.0) * T0; late = cid in failed; basis = "observed" if act is not None else "model"; used = act if act is not None else max(me, DL); gap = used - BP
                e["adm"] += 1; e["late"] += late; e["ontime"] += not late
                if late and act is not None: e["late_logged"].append(f"round {rec['round']}, client {cid}, {act:.2f} s")
                jobs.setdefault(exp, []).append(dict(late=late, act=act, used=used, gap=gap, le=le, lf=lf, me=me)); F.append(f"{exp},{arm},{ep},{j['seed']},{rec['round']},{cid},{rec['load_hogs']['pi3']},{lf:.3f},{BP:.2f},{'late' if late else 'on_time'},{'' if act is None else f'{act:.2f}'},{used:.2f},{basis},{gap:.2f},{le:.2f},{gap - le:.2f}")
        PROV.append(f"| {exp} | {ep} | {j['seed']} | {e['adm']} | {e['late']} | {e['ontime']} | {'; '.join(e['late_logged']) or '-'} | {j['failures']} of {j['failures'] + j['successes']} |")
for src, Jb in jobs.items():                       # one summary per run; runs are NOT pooled (different margin and protocol)
    on = [x for x in Jb if not x["late"]]; lt = [x for x in Jb if x["late"]]; g = float(np.mean([x["gap"] for x in Jb])); le = float(np.mean([x["le"] for x in Jb])); hi = [x for x in Jb if x["lf"] >= 2.0]; lo = [x for x in Jb if x["lf"] < 2.0]; chk = [x["me"] - x["act"] for x in Jb if x["act"] is not None and x["me"] is not None]
    OUT[f"_fig1b|{src}"] = dict(observed=dict(jobs=len(Jb), late=len(lt), on_time=len(on), late_pct=100 * len(lt) / len(Jb), late_with_logged_completion=sum(x["act"] is not None for x in lt), late_logged_times_s=[x["act"] for x in lt if x["act"] is not None], on_time_completion_mean_s=float(np.mean([x["act"] for x in on])) if on else None, deadline_s=DL, benchmark_predicted_s=BP, benchmark_train_s=BENCH_TRAIN, upload_nominal_s=UP_NOM, late_load_ge2=sum(x["late"] for x in hi), jobs_load_ge2=len(hi), late_load_lt2=sum(x["late"] for x in lo), jobs_load_lt2=len(lo), mean_load_factor=float(np.mean([x["lf"] for x in Jb]))),
        model_assisted=dict(mean_time_s=BP + g, gap_s=g, load_explained_s=le, other_s=g - le, load_share_pct=100 * le / g, benchmark_error_unloaded_s=T0 - BENCH_TRAIN, unloaded_train_s=T0, model_minus_observed_on_logged_jobs_s=float(np.mean(chk)) if chk else None, jobs_with_model_time=sum(x["act"] is None for x in Jb)),
        definition="late = listed as failed by the server: the upload was not complete when the round closed at the 105 s deadline (server clock, from the start of the round). A late upload that arrived while the server was still closing the round has a logged completion time above 105 s; it is late.")
open(os.path.expanduser(os.environ.get("ARCS_PAPER", "~/papers/arcs-tpds-exp")) + "/data/fig1b_hw_provenance.md", "w").write("# Fig. 1b hardware count: provenance (generated by analysis6/mech_report.py)\n\nRPi 3B+ ResNet-18 jobs admitted by the benchmark estimator under injected load. Source files: `out/phys/physical_<run>_<arm>_ep<k>.json` (field `log`: `selected`, `failed`, `completions`).\n\n| run | episode | seed | admitted | late (observed) | on time | late jobs with a logged completion | all uploads late in the episode |\n|---|---|---|---|---|---|---|---|\n" + "\n".join(PROV) + "\n\nRuns are listed separately and are not pooled: `tight_bench` is addendum A (benchmark + 20% margin, 5 episodes); `tight3` is run E (benchmark at 5% margin, 8 episodes, other seeds).\n")
P = os.path.expanduser(os.environ.get("ARCS_PAPER", "~/papers/arcs-tpds-exp")); open(f"{P}/data/fig_l3_mechanism.csv", "w").write("\n".join(CSV) + "\n"); open(f"{P}/data/fig1b_hw.csv", "w").write("\n".join(F) + "\n"); json.dump(OUT, open(f"{P}/data/src6/mechanism_summary.json", "w"), indent=1)
for k, v in OUT.items():
    if k.startswith("_"): print(k, json.dumps(v)[:1500])
    elif k.split("|")[0] in ("est:meas:5", "est:meas:10", "est:meas:50", "est:meas:50:pq0.5", "est:meas:5:sf0.3"): print(f"{k:34s} on-time share {v['ontime_share']:.1f}% picked {v['picked_share']:.1f}% jobs {v['job_share']:.0f}% (data {v['data_share']:.0f}%) slow-class {v['slow_class'] if v['slow_class'] is None else round(v['slow_class'], 1)} other {v['other_class']:.1f}")
print("arms x partitions:", len([k for k in OUT if not k.startswith('_')]))
