"""Family A (frozen in manifests/ARCSOPT_PASS6_v1_partA.json): planner, oracle planner and PPO on held-out pairs 9200-9219 in the pass-2 environment; Holm over 16 tests.
Also prints the systems metrics of every pass-2 scheduler layer from the same instrumented runs."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib6 import *
S = range(9200, 9220); O = f"{H}/out/runs/heldoutA"
def L(reg, arm): return {s: json.load(open(f"{O}/{reg}__{arm}__s{s}.json")) for s in S if os.path.exists(f"{O}/{reg}__{arm}__s{s}.json")}
def d(reg, a, b): x, y = L(reg, a), L(reg, b); return np.array([100 * (x[s]["auc"] - y[s]["auc"]) for s in S if s in x and s in y])
def verdict(v): m, lo, hi, *_ = ci(v); return "HELPS" if (m >= 1.0 and lo > 0) else "HURTS" if hi < 0 else "no clear effect"
tests = [(r, a) for r in ("cnn_ordinary", "duty_A", "duty_B", "duty_C") for a in ("cpsat_1round", "planner_H6", "oracle_planner_H6")] + [(r, a) for r in ("duty_A", "cnn_ordinary") for a in ("ppo_long", "ppo_myopic")]
rows = [(r, a, d(r, a, "greedy_measured")) for r, a in tests]; adj = holm([ci(x[2])[5] for x in rows]); out = {}
print("=== Family A: arm minus greedy_measured, TAA pp, 20 held-out pairs (9200-9219), Holm over 16")
for (r, a, x), p in zip(rows, adj): m, lo, hi, sd, n, _ = ci(x); print(f"  {r:13s} {a:18s} {fmt(x)} {verdict(x):15s} Holm p {p:.3f}"); out[f"{r}|{a}"] = dict(mean=float(m), lo=float(lo), hi=float(hi), n=n, holm_p=float(p), verdict=verdict(x))
for r in ("cnn_ordinary", "duty_A", "duty_B", "duty_C"):
    x = d(r, "greedy_measured", "greedy_simple"); print(f"  {r:13s} measured - nominal costs {fmt(x)} | greedy - random {fmt(d(r, 'greedy_measured', 'random_feasible'))} | greedy - static {fmt(d(r, 'greedy_measured', 'static_tier'))}"); out[f"{r}|cost"] = dict(mean=float(x.mean()), lo=float(ci(x)[1]), hi=float(ci(x)[2]))
p2 = os.path.expanduser("~/mlsys-arcs/pass2/out/tracka"); chk = [100 * (L("cnn_ordinary", a)[s]["auc"] - json.load(open(f"{p2}/heldout_cnn_ordinary_{a}_s{s}.json"))["auc"]) for a in ("greedy_measured", "cpsat_1round", "greedy_simple") for s in S]; print(f"  consistency: pass-6 rerun minus frozen pass-2 run, same seeds and arms: mean {np.mean(chk):+.2f} pp, SD {np.std(chk):.2f}, max |diff| {np.max(np.abs(chk)):.2f}")
print("\n=== Systems metrics per scheduler layer (pass-2 environment, 20 held-out pairs; medians over episodes of per-episode statistics)")
KEYS = ("round_s_median", "round_s_p95", "miss_rate", "wasted_share", "budget_use", "time_to_target_s", "decision_ms_median", "decision_ms_p95", "decision_share_of_round"); sysout = {}
for r in ("cnn_ordinary", "duty_A"):
    for a in ("static_tier", "random_feasible", "greedy_simple", "greedy_measured", "cpsat_1round", "planner_H6", "oracle_planner_H6", "ppo_long"):
        R = L(r, a)
        if not R: continue
        v = list(R.values()); g = lambda k: [x["sys"][k] for x in v if x["sys"][k] is not None]; ttt = g("time_to_target_s"); row = dict(taa=100 * np.mean([x["auc"] for x in v]), round_med=np.median(g("round_s_median")), round_p95=np.median(g("round_s_p95")), miss=100 * np.mean(g("miss_rate")), wasted=100 * np.mean(g("wasted_share")), sent_mb=np.mean([x["sys"]["bytes_ok"] for x in v]) / 1e6, wasted_mb=np.mean([x["sys"]["bytes_wasted"] for x in v]) / 1e6, budget=100 * np.mean(g("budget_use")),
                   ttt=np.median(ttt) if len(ttt) >= len(v) / 2 else None, reached=len(ttt), dec_med=np.median(g("decision_ms_median")), dec_p95=np.median(g("decision_ms_p95")), dec_share=100 * np.median(g("decision_share_of_round")))
        sysout[f"{r}|{a}"] = {k: (None if x is None else float(x)) for k, x in row.items()}
        print(f"  {r:13s} {a:18s} TAA {row['taa']:.2f} | round s med {row['round_med']:.2f} p95 {row['round_p95']:.2f} | miss {row['miss']:.1f}% | sent {row['sent_mb']:.1f} MB wasted {row['wasted_mb']:.2f} MB ({row['wasted']:.1f}%) | budget use {row['budget']:.0f}% | time to 70% {('%.0f s' % row['ttt']) if row['ttt'] else 'n/a'} ({row['reached']}/20) | decision ms med {row['dec_med']:.2f} p95 {row['dec_p95']:.1f} = {row['dec_share']:.3f}% of round")
json.dump(dict(contrasts=out, systems=sysout), open(f"{H}/out/familyA.json", "w"), indent=1)
