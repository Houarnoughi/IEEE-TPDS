#!/usr/bin/env python3
"""Pass-6 (revision) data for the paper. Run AFTER data/extract.py:  python3 -I data/extract6.py
Reads the pass-6 result files copied to data/src6/ (summary6.json, familyA.json, summaryE.json, bench_scoring_*.json, run-level means in runs6.json)
and (1) updates the CSVs of Figs. 1, 5, 6c and 7 with the pass-6 rows, (2) writes the CSVs of Figs. 9 and 10, (3) writes the table bodies
data/tab_*.tex and the macros data/numbers6.tex. Every row keeps a src column (file:key). TAA = time-averaged accuracy."""
import csv, json, os, math
D = os.path.dirname(os.path.abspath(__file__)); S6 = json.load(open(f"{D}/src6/summary6.json")); A = json.load(open(f"{D}/src6/familyA.json")); E = json.load(open(f"{D}/src6/summaryE.json")); R = json.load(open(f"{D}/src6/runs6.json"))
def rd(f): return list(csv.DictReader(open(f"{D}/{f}")))
def wr(f, rows, cols=None):
    cols = cols or list(rows[0].keys())
    with open(f"{D}/{f}", "w", newline="") as fh: w = csv.DictWriter(fh, cols, lineterminator="\n"); w.writeheader(); [w.writerow({k: r.get(k, "") for k in cols}) for r in rows]
r2 = lambda x: round(float(x), 2)
def ci(k, src="summary6.json"): v = S6[k]; return r2(v["mean"]), r2(v["lo"]), r2(v["hi"])
OS = "oort:c0.95:b10"; RULE = "rule:excl:2.0+div"

# ---------------------------------------------------------------- Fig. 1
a = rd("fig1a_resource.csv"); keep = {r["label"]: r for r in a}; ca = A["contrasts"]
def row(panel, order, label, fam, fid, m, lo, hi, split, src): return dict(panel=panel, order=order, label=label, family=fam, fid=fid, mean=m, lo=lo, hi=hi, split=split, src=src)
c6 = E["ctl_cost|proxy-proxy@nominal"]; n200 = S6["C1|n200k20_ordinary"]
rows = [dict(keep["Measured costs (replay)"], order=0, label="Costs: replay (24 clients)"), row("a", 1, "Costs: replay (200 clients)", "cost", 1, r2(n200["mean"]), r2(n200["lo"]), r2(n200["hi"]), "held-out", "summary6.json:C1|n200k20_ordinary"),
        dict(keep["Measured costs (FEMNIST)"], order=2, label="Costs: replay (FEMNIST)"), dict(keep["Measured costs (physical)"], order=3, label="Costs: devices (pass 4)"),
        row("a", 4, "Costs: devices (pass 6)", "cost", 1, r2(c6["phys"]), r2(c6["lo"]), r2(c6["hi"]), "physical", "summaryE.json:ctl_cost"), dict(keep["Exact one-round search"], order=5),
        row("a", 6, "Planner with true future", "opt", 2, r2(ca["duty_A|oracle_planner_H6"]["mean"]), r2(ca["duty_A|oracle_planner_H6"]["lo"]), r2(ca["duty_A|oracle_planner_H6"]["hi"]), "held-out", "familyA.json:duty_A|oracle_planner_H6"),
        row("a", 7, "RL with PPO", "opt", 2, r2(ca["duty_A|ppo_long"]["mean"]), r2(ca["duty_A|ppo_long"]["lo"]), r2(ca["duty_A|ppo_long"]["hi"]), "held-out", "familyA.json:duty_A|ppo_long"), dict(keep["Offline tuning (BO)"], order=8)]
wr("fig1a_resource.csv", rows)
b = rd("fig1b_quality.csv"); kb = {r["label"]: r for r in b}; o = S6["B|quality80"]; h = S6["head20|p4|quality80"]
rows = [dict(kb["Random selection"], order=0), row("b", 1, "Oort (with safeguards)", "oort", 8, r2(o["mean"]), r2(o["lo"]), r2(o["hi"]), "held-out", "summary6.json:B|quality80"), dict(kb["Loss rule"], order=2), dict(kb["FLTrust score"], order=3), dict(kb["Learned signal"], order=4),
        row("b", 9, "Hindsight headroom", "head", 6, r2(h["mean"]), r2(h["lo"]), r2(h["hi"]), "held-out", "summary6.json:head20|p4|quality80 (20 pairs)")]
wr("fig1b_quality.csv", rows)

og = rd("overview_gains.csv"); v1, v2 = S6["B|pooled|oort"], S6["B|pooled|lcval+div-oort"]
og[2].update(step="Oort safeguards over naive", mean=r2(v1["mean"]), lo=r2(v1["lo"]), hi=r2(v1["hi"]), src="summary6.json:B|pooled|oort"); og[3].update(step="learned over Oort", mean=r2(v2["mean"]), lo=r2(v2["lo"]), hi=r2(v2["hi"]), src="summary6.json:B|pooled|lcval+div-oort"); wr("overview_gains.csv", og)

# ---------------------------------------------------------------- Fig. 5: pass-6 physical contrasts (open markers: fid 4 cost, 5 signal)
p = [r for r in rd("fig5_phys_replay.csv") if "(P6)" not in r["label"]]
for lab, key, fam, fid, n in (("Costs: controlled (P6)", "ctl_cost|proxy-proxy@nominal", "cost", 4, 12), ("Costs: contended (P6)", "cont_cost|proxy-proxy@nominal", "cost", 4, 8), ("Costs: no Pi 4 (P6)", "nopi4_cost|proxy-proxy@nominal", "cost", 4, 8),
                               ("Learned: noise 80pct (P6)", "ctl_signal|lcval+div-proxy", "signal", 5, 12), ("Loss rule: noise 80pct (P6)", "ctl_signal|rule:excl:2.0+div-proxy", "signal", 5, 12), ("Learned - rule (P6)", "ctl_signal|lcval+div-rule:excl:2.0+div", "signal", 5, 12), ("P3 signal: skew (P6)", "ctl_skew|learned3-proxy", "signal", 5, 16)):
    v = E[key]; p.append(dict(label=lab, family=fam, fid=fid, episodes=n, phys=r2(v["phys"]), phys_lo=r2(v["lo"]), phys_hi=r2(v["hi"]), rep=r2(v["replay"]), rep_lo=r2(v["rlo"]), rep_hi=r2(v["rhi"]), src_phys=f"summaryE.json:{key}", src_rep=f"summaryE.json:{key}"))
wr("fig5_phys_replay.csv", p)

# ---------------------------------------------------------------- Fig. 6c: held-out search / planning / RL contrasts (ho = 1 held-out, 0 development)
c = [dict(r, ho=1 if r["split"] == "held-out" else 0) for r in rd("fig6_contrasts.csv") if "pass6" not in r.get("src", "") and "familyA" not in r.get("src", "") and "summary6" not in r.get("src", "")]
c = [r for r in c if not (r["kind"] in ("2", "3", "4") and not r["label"].startswith("duty + quality"))]            # development planner / RL rows are replaced by held-out ones
add = [(1, f"{g} cpsat", ca[f"{g}|cpsat_1round"], f"familyA.json:{g}|cpsat_1round") for g in ("duty_A", "duty_B", "duty_C")] + [(1, k[3:], S6[k], f"summary6.json:{k}") for k in S6 if k.startswith("C2|n")] + [(1, "resnet18 " + k[9:], S6[k], f"summary6.json:{k}") for k in ("D|search|proxy", "D|search|lcval") if k in S6]
for kind, lab, v, src in add: c.append(dict(kind=kind, xpos=0, label=lab, mean=r2(v["mean"]), lo=r2(v["lo"]), hi=r2(v["hi"]), split="held-out", src=src, ho=1))
s1 = [r for r in c if str(r["kind"]) == "1"]
for j, r in enumerate(s1): r["xpos"] = round(0.52 + 1.06 * j / max(1, len(s1) - 1), 4)
for kind, arm, x0 in ((2, "planner_H6", 2.06), (3, "oracle_planner_H6", 2.81), (4, "ppo_long", 3.52)):
    regs = ("cnn_ordinary", "duty_A", "duty_B", "duty_C") if kind < 4 else ("duty_A", "cnn_ordinary")
    for j, g in enumerate(regs): v = ca[f"{g}|{arm}"]; c.append(dict(kind=kind, xpos=round(x0 + 0.12 * j, 3), label=f"{g} {arm}", mean=r2(v["mean"]), lo=r2(v["lo"]), hi=r2(v["hi"]), split="held-out", src=f"familyA.json:{g}|{arm}", ho=1))
for j, g in enumerate(("duty_A", "cnn_ordinary")): v = ca[f"{g}|ppo_myopic"]; c.append(dict(kind=4, xpos=round(3.76 + 0.12 * j, 3), label=f"{g} ppo_myopic", mean=r2(v["mean"]), lo=r2(v["lo"]), hi=r2(v["hi"]), split="held-out", src=f"familyA.json:{g}|ppo_myopic", ho=1))
wr("fig6_contrasts.csv", c, ["kind", "xpos", "label", "mean", "lo", "hi", "split", "src", "ho"]); N_SEARCH = len(s1)

# ---------------------------------------------------------------- Fig. 7: headroom and share on all 20 pairs
hr = rd("fig7_headroom.csv"); sh = rd("fig7_share.csv"); shd = {r["label"]: r for r in sh}
for r in hr:
    for pz in ("p4", "p5"):
        k = f"head20|{pz}|{r['regime']}"
        if k in S6 and ((pz == "p4") == (r["pass"] == "pass4")):
            r.update(head=r2(S6[k]["mean"]), head_lo=r2(S6[k]["lo"]), head_hi=r2(S6[k]["hi"]), src_head=f"summary6.json:{k} (20 pairs)"); ks = f"share|{pz}|{r['regime']}|learned"
            if ks in S6: shd.setdefault(r["label"], dict(label=r["label"], ypos=r["ypos"])).update(share=int(round(100 * S6[ks]["share20"])), src=f"summary6.json:{ks} (20 pairs)")
wr("fig7_headroom.csv", hr); wr("fig7_share.csv", sorted(shd.values(), key=lambda r: float(r["ypos"])), ["label", "ypos", "share", "src"])

# ---------------------------------------------------------------- Fig. 9: Oort and quality checks
pooled = [("Oort (public defaults)", 8, S6["B|pooled|oort_defaults"], "B|pooled|oort_defaults"), ("Oort (tuned on dev.)", 8, S6["B|pooled|oort"], "B|pooled|oort"), ("Loss rule (no coverage)", 4, S6["F|pooled"], "F|pooled"),
          ("Loss rule + coverage", 4, dict(mean=5.28, lo=4.62, hi=5.94), "RESULTS_pass5.txt:16"), ("FLTrust score", 4, dict(mean=5.45, lo=4.80, hi=6.09), "RESULTS_pass5.txt:105"), ("Learned signal", 5, dict(mean=6.11, lo=5.30, hi=6.93), "RESULTS_pass5.txt:16"),
          ("Learned (scoring charged)", 5, dict(mean=S6["G|lcval+div"]["gain_charged"], lo=S6["G|lcval+div"]["gain_charged_lo"], hi=S6["G|lcval+div"]["gain_charged_hi"]), "G|lcval+div")]
wr("fig9_pooled.csv", [dict(label=l, order=j, fid=f, mean=r2(v["mean"]), lo=r2(v["lo"]), hi=r2(v["hi"]), src=s) for j, (l, f, v, s) in enumerate(pooled)])
abl = [("participation cap", "no blacklist"), ("duration penalty + pacer", "no duration penalty / pacer"), ("exploration", "no exploration"), ("probabilistic sampling", "no probabilistic sampling"), ("utility clipping", "no clipping"), ("all of the above", "none of the safeguards")]
wr("fig9_ablation.csv", [dict(label=l, order=j, mean=r2(S6[f"B|ablation|{k}"]["mean"]), lo=r2(S6[f"B|ablation|{k}"]["lo"]), hi=r2(S6[f"B|ablation|{k}"]["hi"]), sig=int(S6[f"B|ablation|{k}"]["holm_p"] < 0.05), src=f"summary6.json:B|ablation|{k}") for j, (l, k) in enumerate(abl)])
names = {"random": "random", "proxy": "naive loss-seeking", OS: "Oort", RULE: "loss rule", "fltrust": "FLTrust score", "lcval+div": "learned"}; fidm = {"random": 3, "proxy": 9, OS: 8, RULE: 4, "fltrust": 4, "lcval+div": 5}
ancm = {"random": 2, "proxy": 2, OS: 1, RULE: 3, "fltrust": 1, "lcval+div": 2}          # label side: 1 right, 2 left, 3 below
wr("fig9_sys.csv", [dict(label=names[a], fid=fidm[a], anc=ancm[a], round_s=r2(S6[f"sys|quality80|{a}"]["round_med"]), bad=r2(R["bad|quality80|" + a]), t70=r2(S6[f"sys|quality80|{a}"]["ttt"]), src=f"summary6.json:sys|quality80|{a}; runs6.json") for a in names])

# ---------------------------------------------------------------- Fig. 10: scale and ResNet-18
SET = [("N=100 K=10", "n100k10"), ("N=100 K=20", "n100k20"), ("N=200 K=10", "n200k10"), ("N=200 K=20", "n200k20")]
cost = [("N=24 (CNN)", dict(mean=2.74, lo=2.18, hi=3.30), "RESULTS_pass2.txt:11")] + [(l, S6[f"C1|{k}_ordinary"], f"summary6.json:C1|{k}_ordinary") for l, k in SET] + [("N=24 (FEMNIST)", dict(mean=1.94, lo=1.57, hi=2.32), "RESULTS_pass5.txt:109"), ("N=24 (R18)", S6["D|cost"], "summary6.json:D|cost")]
wr("fig10_cost.csv", [dict(label=l, order=j, mean=r2(v["mean"]), lo=r2(v["lo"]), hi=r2(v["hi"]), src=s) for j, (l, v, s) in enumerate(cost)])
srch = [("N=24 (CNN)", dict(mean=-0.14, lo=-0.30, hi=0.02), "RESULTS_pass2.txt:12")] + [(l, S6[f"C2|{k}_ordinary cpsat:proxy-proxy"], f"summary6.json:C2|{k}_ordinary") for l, k in SET] + [("N=24 (FEMNIST)", dict(mean=0.07, lo=-0.16, hi=0.30), "RESULTS_pass5.txt:114"), ("N=24 (R18)", S6["D|search|proxy"], "summary6.json:D|search|proxy")]
wr("fig10_search.csv", [dict(label=l, order=j, mean=r2(v["mean"]), lo=r2(v["lo"]), hi=r2(v["hi"]), src=s) for j, (l, v, s) in enumerate(srch)])
q = []; rowsq = [(f"{l} noise 30%", f"C3|{k}_noise30") for l, k in SET] + [(f"{l} class-dep.", f"C3|{k}_classdep40") for l, k in SET] + [("R18 noise 30%", "D|cifarp_noise30"), ("R18 noise 80%", "D|cifarp_quality80")]
for j, (l, k) in enumerate(rowsq):
    for a, aid, dy in ((OS, 8, -0.27), (RULE, 4, -0.09), ("fltrust", 7, 0.09), ("lcval+div", 5, 0.27)):
        v = S6[f"{k}|{a}"]; q.append(dict(label=l.replace("%", "\\%"), row=j, ypos=round(j + dy, 2), aid=aid, mean=r2(v["mean"]), lo=r2(v["lo"]), hi=r2(v["hi"]), helps=int(v["verdict"] == "HELPS"), src=f"summary6.json:{k}|{a}"))
wr("fig10_quality.csv", q); wr("fig10_qrows.csv", [dict(label=l.replace("%", "\\%"), row=j) for j, (l, k) in enumerate(rowsq)])

# ---------------------------------------------------------------- tables
def f(x, n=2): return "--" if x is None else f"{x:.{n}f}"
IDLE = json.load(open(f"{D}/src6/idle_decision.json")) if os.path.exists(f"{D}/src6/idle_decision.json") else {}
def idle(key, v):
    """Decision time column: idle-machine measurement (one process, load average below 1.1) where it exists; otherwise the value of the instrumented rerun, which shared the machine."""
    return f"{IDLE[key]['dec_med']:.1f} / {IDLE[key]['dec_p95']:.1f}" if key in IDLE else f"{v['dec_med']:.1f} / {v['dec_p95']:.1f}$^\\dagger$"
sy = A["systems"]; L = []
for a, nm in (("random_feasible", "random feasible"), ("static_tier", "static tier rule"), ("greedy_simple", "greedy, nominal costs"), ("greedy_measured", "greedy, measured costs"), ("cpsat_1round", "CP-SAT, one round"), ("planner_H6", "planner, 6 rounds"), ("oracle_planner_H6", "planner, true future"), ("ppo_long", "PPO policy")):
    v = sy[f"cnn_ordinary|{a}"]; L.append(f"{'No defect' if not L else ''} & {nm} & {f(v['taa'])} & {f(v['round_med'])} & {f(v['round_p95'])} & {f(v['miss'],1)} & {f(v['sent_mb'],1)} & {f(v['wasted_mb'])} & {f(v['budget'],0)} & {f(v['ttt'],0)} & {idle('p2|' + a, v)} \\\\")
L.append("\\midrule")
for j, (a, nm) in enumerate((("random", "random feasible"), ("proxy", "naive loss-seeking"), (OS, "Oort (safeguards)"), ("rule:excl:2.0", "loss rule, no coverage"), (RULE, "loss rule + coverage"), ("fltrust", "FLTrust score"), ("lcval+div", "learned signal"))):
    v = S6[f"sys|quality80|{a}"]; L.append(f"{'Noise 80\\%' if j == 0 else ''} & {nm} & {f(v['taa'])} & {f(v['round_med'])} & {f(v['round_p95'])} & {f(v['miss'],1)} & {f(v['sent_mb'],1)} & {f(v['wasted_mb'])} & {f(v['budget'],0)} & {f(v['ttt'],0)} & {idle('q80|' + a, v)} \\\\")
open(f"{D}/tab_systems.tex", "w").write("\n".join(L) + "\n")
B = {k: json.load(open(f"{D}/src6/bench_scoring_{k}.json")) for k in ("cnn_cuda0_K6", "cnn_cpu_K6", "cnn_cuda0_K20", "cnn_cpu_K20", "resnet18p_cuda0_K6", "resnet18p_cpu_K6")}; L = []
for lab, kg, kc, rk, dl in (("CNN, $N{=}24$, $K{=}6$", "cnn_cuda0_K6", "cnn_cpu_K6", "round|quality80", 4.0), ("CNN, $N{=}200$, $K{=}20$", "cnn_cuda0_K20", "cnn_cpu_K20", "round|n200k20_noise30", 4.0), ("ResNet-18, $K{=}6$", "resnet18p_cuda0_K6", "resnet18p_cpu_K6", "round|cifarp_noise30", 90.0)):
    for dev, k in (("GPU", kg), ("CPU", kc)):
        l, t = B[k]["learned_scoring_ms"][0], B[k]["fltrust_score_ms"][0]; rt = R[rk]; pc = lambda ms: f"{100*ms/1e3/rt:.1f} / {100*ms/1e3/dl:.1f}"
        L.append(f"{lab if dev == 'GPU' else ''} & {dev} & {l:.0f} & {pc(l)} & {t:.0f} & {pc(t)} \\\\")
open(f"{D}/tab_scoring.tex", "w").write("\n".join(L) + "\n")
def pc(key): v = E[key]; return f"${v['phys']:+.2f}$ \\ci{{{v['lo']:.2f}}}{{{v['hi']:.2f}}}", (f"${v['replay']:+.2f}$" if v.get("replay") is not None else "--"), v["n"]
L = []
for lab, key in (("Costs, controlled", "ctl_cost|proxy-proxy@nominal"), ("Costs, contended", "cont_cost|proxy-proxy@nominal"), ("Costs, no Pi 4B", "nopi4_cost|proxy-proxy@nominal"), ("Learned $-$ naive, noise 80\\%", "ctl_signal|lcval+div-proxy"), ("Loss rule $-$ naive, noise 80\\%", "ctl_signal|rule:excl:2.0+div-proxy"), ("Learned $-$ loss rule", "ctl_signal|lcval+div-rule:excl:2.0+div"), ("Pass-3 signal $-$ naive, skew", "ctl_skew|learned3-proxy"), ("Costs, ResNet-18", "cifar_cost|proxy-proxy@nominal")):
    if key in E: a, b, n = pc(key); L.append(f"{lab} & {n} & {a} & {b} \\\\")
L.append("\\midrule")
for lab, k in (("$\\Delta$ contended $-$ controlled", "AB|contention|contrast"), ("$\\Delta$ no Pi 4B $-$ controlled", "AB|without Pi 4|contrast")): v = E[k]; L.append(f"{lab} & 8 & ${v['diff']:+.2f}$ \\ci{{{v['lo']:.2f}}}{{{v['hi']:.2f}}} & -- \\\\")
open(f"{D}/tab_confounds.tex", "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- macros for sentences that depend on the last runs
M = {}
hs = [(k, S6.get(f"C3|head|{k}_noise30")) for _, k in SET]; hs = [(k, v) for k, v in hs if v and v["n"] >= 20]
if len(hs) == 4:
    lo, hi = min(v["mean"] for _, v in hs), max(v["mean"] for _, v in hs); sho = [S6[f"C3|{k}_noise30|{OS}"]["mean"] / v["mean"] for k, v in hs]; shl = [S6[f"C3|{k}_noise30|lcval+div"]["mean"] / v["mean"] for k, v in hs]
    M["ScaleHeadSentence"] = f"Of the sampled-pool headroom there ({lo:.1f}--{hi:.1f}\\pp), Oort recovers {100*min(sho):.0f}--{100*max(sho):.0f}\\% and the learned signal {100*min(shl):.0f}--{100*max(shl):.0f}\\%."
else: M["ScaleHeadSentence"] = ""
M["CifHeadN"] = f"{S6['D|head|cifarp_noise30']['mean']:.1f}" if "D|head|cifarp_noise30" in S6 else "\\PH{headroom}"
X = json.load(open(f"{D}/src6/extra6.json")) if os.path.exists(f"{D}/src6/extra6.json") else {}
M["SkewSentence"] = X.get("SkewSentence", ""); M["QuietSentence"] = X.get("QuietSentence", ""); M["NSearch"] = str(N_SEARCH)
open(f"{D}/numbers6.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items())); print("extract6 ok; search contrasts:", N_SEARCH, "| macros:", {k: v[:60] for k, v in M.items()})
