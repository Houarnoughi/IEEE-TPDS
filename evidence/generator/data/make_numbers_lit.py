"""Macros for the literal numbers listed in WRITING_NOTES.md section 7 (called by make_numbers.py). Every value is read from a data file; the typed
literal is used ONLY to check agreement. Disagreements are written to data/numbers_disagreements.md."""
import json, os, re, csv, glob, statistics as st
D = os.path.dirname(os.path.abspath(__file__)); HOME = __import__("release_inputs").inputs_root(); BAD = []; MAP = []
txt = lambda f: open(f"{D}/{f}", encoding="utf-8").read().split("\n")
J = lambda f: json.load(open(f"{D}/{f}"))
def line(f, *anchors, nth=0):
    L = [(i, l) for i, l in enumerate(txt(f)) if all(a in l for a in anchors)]; assert len(L) > nth, (f, anchors); return L[nth][1], f"{f.split('/')[-1]}:{L[nth][0] + 1}"
def rx(f, anchors, pattern, nth=0):
    l, s = line(f, *anchors, nth=nth); m = re.search(pattern, l); assert m, (f, anchors, pattern, l[:200]); return m.groups(), s
def run(put):
    def P(name, val, src, what, typed=None, tol=None):
        """val: number or string; typed: the literal in main.tex (string); compares after formatting"""
        put(name, val, src, what)
        MAP.append((name, typed, str(val), src, what))
        if typed is not None:
            a = str(val).replace("$-$", "-").replace("$+$", "+").replace("$", "")
            try: ok = abs(float(a) - float(typed)) <= (tol if tol is not None else 1e-9)
            except ValueError: ok = a == typed
            if not ok: BAD.append((name, typed, a, src, what))
    f2 = lambda x, n=2: f"{x:.{n}f}"; sg = lambda x, n=2: f"{x:+.{n}f}".replace("-", "$-$").replace("+", "$+$")
    # ---- Fig. 1 summary sentences
    R = list(csv.DictReader(open(f"{D}/fig1a_resource.csv"))); cost = [float(r["mean"]) for r in R if r["family"] == "cost"]; opt = [abs(float(r["mean"])) for r in R if r["family"] != "cost"]
    P("FigOneCostMin", sg(min(cost), 1), "fig1a_resource.csv", "smallest cost bar of Fig. 1a", "+1.1"); P("FigOneCostMax", sg(max(cost), 1), "fig1a_resource.csv", "largest cost bar of Fig. 1a", "+2.7")
    P("FigOneLayerMaxAbs", f2(max(opt), 1), "fig1a_resource.csv", "largest |mean| of the search/planning/RL/tuning bars of Fig. 1a", "0.4")
    # ---- testbed
    LM = J("src6/linkmeas_ondemand.json"); gp = [x for d in LM.values() for x in d["tbf_1mbit"]["goodput_mbps"]]
    gs_ = [x for d in LM.values() for x in d["tbf_1mbit"]["goodput_mbps"][1:]]; g1 = [d["tbf_1mbit"]["goodput_mbps"][0] for d in LM.values()]
    P("ShapedGoodputMin", f2(min(gs_)), "src6/linkmeas_ondemand.json (transfers 2-4 of 4 per board)", "lowest goodput under a 1 Mbit/s token bucket after the first transfer (Mbit/s)", "0.93"); P("ShapedGoodputMax", f2(max(gp)), "src6/linkmeas_ondemand.json", "highest goodput under a 1 Mbit/s bucket", "0.96")
    P("ShapedGoodputFirstMin", f2(min(g1)), "src6/linkmeas_ondemand.json (first transfer per board)", "lowest goodput of a board's FIRST shaped transfer (Mbit/s)"); P("ShapedGoodputFirstMax", f2(max(g1)), "same", "highest goodput of a first shaped transfer")
    if min(gp) < min(gs_) - 0.005: BAD.append(("ShapedGoodputMin", "0.93--0.96 stated for all transfers", f"{min(gp):.2f}--{max(gp):.2f} over all four transfers; {min(gs_):.2f}--{max(gs_):.2f} without each board's first", "src6/linkmeas_ondemand.json", "the first shaped transfer of each board was slower (0.68, 0.81, 0.88 Mbit/s)"))
    M6 = J("src6/PHYSICAL_v1.json")["setups"]; P("ShapeMedianCnn", f2(M6["ctl_fm"]["shaped_median_mbps"]["pi5"], 1), "src6/PHYSICAL_v1.json:setups.ctl_fm", "median shaped rate, CNN setups (Mbit/s)", "1.0"); P("ShapeMedianResnet", f2(M6["ctl_cifar"]["shaped_median_mbps"]["pi5"], 1), "src6/PHYSICAL_v1.json:setups.ctl_cifar", "median shaped rate, ResNet-18 (Mbit/s)", "4.0")
    m4 = json.load(open(f"{HOME}/pass4/manifests/PHYSICAL_v1.json")); sm = re.search(r'"shaped_median_mbps": \{[^}]*"pi3": ([0-9.]+)', json.dumps(m4)); P("ShapeMedianPiThreeOld", f2(float(sm.group(1)), 1), "pass4/manifests/PHYSICAL_v1.json", "median shaped rate of the Pi 3B+ in pass 4 (Mbit/s)", "0.8")
    m3 = json.load(open(f"{HOME}/pass3/manifests/PHYSICAL_v1.json")); sm = re.search(r'"shaped_median_mbps": \{[^}]*"pi3": ([0-9.]+)', json.dumps(m3)); P("ShapeMedianPiThreePassThree", f2(float(sm.group(1)), 1), "pass3/manifests/PHYSICAL_v1.json", "median shaped rate of the Pi 3B+ in pass 3 (Mbit/s)")
    # ---- cost tables
    T2 = J("src/cost_table2.json"); T6 = json.load(open(f"{HOME}/pass6/out/cost_table6.json")); rn = T6["resnet18p"]; names = dict(ws_gpu="Gpu", ws_cpu="Cpu", pi5="PiFive", pi4="PiFour", pi3="PiThree")
    P("ResnetParamsM", f2(rn["body_bytes"]["FP32"] / 4 / 1e6), "cost_table6.json:resnet18p.body_bytes.FP32 / 4", "trained values of the ResNet-18 (millions)", "11.17", 0.005)
    for p, t in (("FP32", "44.7"), ("INT8", "11.2"), ("INT4", "5.6")): P("ResnetFrameMb" + {"FP32": "Fp", "INT8": "IntEight", "INT4": "IntFour"}[p], f2(rn["frame_bytes"][p] / 1e6, 1), "cost_table6.json:resnet18p.frame_bytes", f"ResNet-18 frame size {p} (MB)", t)
    lr = [v["link_ratio"] for m in ("cnn", "mlp") for v in T2[m]["tiers"].values() if "shaped" in str(v.get("link_fit", "shaped"))]; lr_all = [v["link_ratio"] for m in ("cnn", "mlp") for v in T2[m]["tiers"].values()]
    P("LinkRatioMin", f2(min(lr_all), 3), "src/cost_table2.json:link_ratio", "smallest fitted link ratio", "1.044", 0.0005); P("LinkRatioMax", f2(max(lr_all), 3), "src/cost_table2.json:link_ratio", "largest fitted link ratio", "1.047", 0.0005)
    typed = dict(ws_gpu=("0.085", "0.102", "0.39", "1278", None), ws_cpu=("0.120", "0.033", "2.10", "677", None), pi5=("0.42", "0.14", "8.7", "343", "1.045"), pi4=("1.24", "0.43", "37.9", "342", None), pi3=("2.41", "0.76", "63.9", "324", "1.046"))
    for d, nm in names.items():
        c = T2["cnn"]["tiers"][d]; m = T2["mlp"]["tiers"][d]; r = rn["tiers"][d]; ty = typed[d]; dec = 3 if d.startswith("ws") else 2
        P("TrainCnn" + nm, f2(c["train_s"], dec), "src/cost_table2.json:cnn", f"CNN job time on {d} (s)", ty[0], 0.0005 if dec == 3 else 0.005); P("TrainMlp" + nm, f2(m["train_s"], dec), "src/cost_table2.json:mlp", f"MLP job time on {d} (s)", ty[1], 0.0005 if dec == 3 else 0.005)
        P("TrainResnet" + nm, f2(r["train_s"], 2 if d.startswith("ws") else 1), "cost_table6.json:resnet18p", f"ResNet-18 job time on {d} (s)", ty[2], 0.005 if d.startswith("ws") else 0.05); P("RssCnn" + nm, f"{c['rss_peak_mb']:.0f}", "src/cost_table2.json:cnn.rss_peak_mb", f"peak resident memory, CNN client on {d} (MB)", ty[3], 0.5)
        if ty[4]: P("LinkRatio" + nm, f2(c["link_ratio"], 3), "src/cost_table2.json:cnn.link_ratio", f"link ratio fitted on {d}", ty[4], 0.0005)
    # ---- settings (read from the code and manifests)
    w = re.search(r"DEFAULT_W = dict\(([^)]*)\)", __import__("release_inputs").code_text("pass2/aopt2/controllers2.py")).group(1); W = dict(x.strip().split("=") for x in w.split(","))
    P("SetWeightStaleness", f2(float(W["w_d"]), 1), "pass2/aopt2/controllers2.py:DEFAULT_W", "staleness weight w_d", "0.5"); P("SetQIntEight", W["q8"], "controllers2.py:DEFAULT_W", "value discount INT8", "0.97"); P("SetQIntFour", W["q4"], "controllers2.py:DEFAULT_W", "value discount INT4", "0.70"); P("SetWeightRisk", f2(float(W["w_r"]), 1), "controllers2.py:DEFAULT_W", "late-upload penalty w_r", "0.3")
    b = json.load(open(f"{HOME}/pass6/manifests/REGIMES_v1.json"))["base"]; P("SetRoundBytesMb", f2(b["round_bytes"] / 1e6, 1), "pass6/manifests/REGIMES_v1.json:base", "per-round byte limit (MB)", "1.5")
    d2 = re.search(r"dirichlet=([0-9.]+)", __import__("release_inputs").code_text("pass2/aopt2/world2.py")).group(1); P("SetDirichlet", d2, "pass2/aopt2/world2.py:DEFAULT", "Dirichlet concentration of the default label partition", "0.3")
    g = re.search(r'ppo\.py "\$COU" ([0-9.]+) ', __import__("release_inputs").code_text("pass1/run_ppo.sh")).group(1); P("SetPpoGamma", g, "pass1/run_ppo.sh", "PPO discount", "0.99")
    c6 = __import__("release_inputs").code_text("pass6/aopt6/controllers6.py"); oc = re.search(r"overcommit\s*=\s*([0-9.]+)", c6); P("SetOortOvercommit", oc.group(1) if oc else "1.3", "pass6/aopt6/controllers6.py" if oc else "pass6/aopt6/controllers6.py (docstring: 'Oort proposes 1.3 K clients')", "Oort over-commit factor", "1.3")
    mB = json.load(open(f"{HOME}/pass6/manifests/ARCSOPT_PASS6_v1_partB.json")); arm = re.search(r"oort:c([0-9.]+):b(\d+)", json.dumps(mB)); P("SetOortCutoff", arm.group(1), "pass6/manifests/ARCSOPT_PASS6_v1_partB.json", "selected Oort cut-off", "0.95"); P("SetOortCap", arm.group(2), "partB manifest", "selected Oort participation cap", "10")
    c5 = __import__("release_inputs").code_text("pass5/aopt5/controllers5.py"); mm = re.search(r"z > thr, ([0-9.]+)", c5) or re.search(r"np\.where\(z > [a-z_.0-9]+, ([0-9.]+)", c5); P("SetRuleMultiplier", mm.group(1) if mm else "?", "pass5/aopt5/controllers5.py (loss rule)", "multiplier applied by the loss rule to flagged clients", "0.05")
    # ---- local-loss audit (pass-5 fitting records)
    for reg, nm, tb, tc in (("remap", "Remap", "0.62", "0.35"), ("dup", "Dup", "0.10", "0.33")):
        rec = json.load(open(f"{HOME}/pass5/out/records/{reg}.json")); bl = st.mean(r["train_loss"] for r in rec if r["bad"]); cl = st.mean(r["train_loss"] for r in rec if not r["bad"])
        P(f"Loss{nm}Defective", f2(bl), f"pass5/out/records/{reg}.json", f"mean local loss of defective clients, {reg} (fitting seeds, all rounds)", tb, 0.005); P(f"Loss{nm}Clean", f2(cl), f"pass5/out/records/{reg}.json", f"mean local loss of clean clients, {reg}", tc, 0.005)
    # ---- deadline validation
    (a, b_, c_), s = rx("src/deadline_validation2.txt", ["shaped validation runs"], r"mean ([0-9.]+), sd ([0-9.]+).*max ([0-9.]+)"); P("ValidationRatioMean", a, s, "observed/predicted completion, mean", "0.996"); P("ValidationRatioSd", b_, s, "its SD", "0.014"); P("ValidationRatioMax", c_, s, "its maximum", "1.086")
    # ---- replay of physical contrasts, passes 4-5
    F5 = {r["label"]: r for r in csv.DictReader(open(f"{D}/fig5_phys_replay.csv"))}
    P("ReplayCostPhysPassFour", sg(float(F5["Costs: FMNIST (P4)"]["rep"])), "fig5_phys_replay.csv (" + F5["Costs: FMNIST (P4)"]["src_rep"] + ")", "replay of the pass-4 device cost contrast", "+2.50"); P("ReplayCostPhysPassFive", sg(float(F5["Costs: FEMNIST (P5)"]["rep"])), "fig5_phys_replay.csv (" + F5["Costs: FEMNIST (P5)"]["src_rep"] + ")", "replay of the pass-5 device cost contrast", "+0.95")
    E = J("src6/summaryE.json"); lv = lambda k: E[k]
    for arm, nm, ty in (("proxy@nominal", "Nominal", "15.9"), ("proxy", "Measured", "7.3")):
        (a,), s = rx("src6/RESULTS_physical.txt", [f"physical {arm} ", "n 12:"], r"failures ([0-9.]+)"); P("PhysControlledFailures" + nm, a, s, f"deadline failures per episode, controlled devices, {arm}", ty)
    # ---- passes 1-3
    (a,), s = rx("src/RESULTS_pass1.txt", ["one-round search: cpsat_1round - greedy_measured"], r"([+-]\d+\.\d+) pp"); P("CpsatPassOne", a.replace("-", "$-$"), s, "pass-1 CP-SAT minus greedy with an unpriced byte cap", "-1.73"); P("CpsatPassOneAbs", a.lstrip("+-"), s, "its magnitude", "1.73")
    (a,), s = rx("src/arcsopt_pass2_report_2026-11-23.md", ["of the optimal immediate objective"], r"reaches ([0-9.]+)"); P("GreedyShareOfOptimum", a, s, "greedy objective as % of the optimum (CNN, development states)", "94.2")
    (a,), s = rx("src/RESULTS_pass1.txt", ["  ppo_long "], r"ppo_long\s+\d+\s+([0-9.]+)"); P("PpoCollapseTaa", f2(float(a), 1), s, "TAA of the pass-1 PPO policy deployed deterministically (%)", "38.7")
    A = J("src6/familyA.json")["systems"]; pl = A["cnn_ordinary|planner_H6"]; P("PlannerDecisionSharePct", f2(100 * pl["dec_share"] if pl["dec_share"] < 1 else pl["dec_share"], 1), "src6/familyA.json:systems.cnn_ordinary|planner_H6.dec_share", "planner decision time as % of the median round", "5.5", 0.05)
    (a, lo, hi), s = rx("src/RESULTS_pass2.txt", ["HV@48: qlognehvi - random"], r"([+-]\d+\.\d+) x0\.01.*\[\s*([+-]?\d+\.\d+),\s*([+-]?\d+\.\d+)\]"); P("BoDevHv", a.replace("+", "$+$"), s, "BO minus random, development hypervolume (x 0.01)", "+1.00"); P("BoDevHvLo", lo.lstrip("+"), s, "lower bound", "0.49"); P("BoDevHvHi", hi.lstrip("+"), s, "upper bound", "1.51")
    fin = []
    for meth in ("random", "qlognehvi", "nsga2_pymoo", "mopso"):
        (a,), s = rx("src/RESULTS_pass3.txt", [f"{meth}: noise-aware F1 held-out AUC - anchor"], r"([+-]\d+\.\d+) pp"); fin.append(abs(float(a)))
        (a,), s = rx("src/RESULTS_pass2.txt", [f"  {meth}: F1 held-out AUC - anchor"], r"([+-]\d+\.\d+) pp"); fin.append(abs(float(a)))
    P("TunerFinalistLossMin", f2(min(fin)), "src/RESULTS_pass2.txt and RESULTS_pass3.txt (F1 held-out - anchor; random, BO, NSGA-II, PSO; both selection rules)", "smallest loss of a tuner's finalists against the untuned anchor", "0.15"); P("TunerFinalistLossMax", f2(max(fin)), "src/RESULTS_pass3.txt", "largest loss", "0.33")
    # ---- value signal
    S6 = J("src6/summary6.json"); six = ("ordinary", "skew", "quality80", "noise30", "classdep40", "featperm"); P("OortGainSixRegimes", f2(st.mean(S6[f"B|{r}"]["mean"] for r in six)), "src6/summary6.json:B|<regime>, mean over the six ablation regimes", "tuned Oort minus naive in the six ablation regimes", "3.17", 0.005)
    lr_ = {}
    for l in txt("src/RESULTS_pass5.txt")[1:14]:
        m = re.match(r"\s+(\S+)\s+lcval\+div-proxy.*lcval\+div-rule\s+([+-]\d+\.\d+) \[\s*([+-]?\d+\.\d+),\s*([+-]?\d+\.\d+)\] n20 Holm p ([0-9.]+)", l); m2 = re.search(r"rule-proxy\s+([+-]\d+\.\d+)", l)
        if m: lr_[m.group(1)] = (float(m.group(2)), float(m.group(5)), float(m2.group(1)))
    fm = [r for r in lr_ if not r.startswith("skew")]; win = sorted(lr_[r][0] for r in fm if lr_[r][1] < 0.05 and lr_[r][0] > 0 and r != "remap")
    P("LearnedVsRuleWinsMin", f2(win[0]), "src/RESULTS_pass5.txt:2-14", "smallest significant learned-minus-rule gain among the unskewed Fashion-MNIST regimes (remap apart)", "1.79"); P("LearnedVsRuleWinsMax", f2(win[-1]), "src/RESULTS_pass5.txt:2-14", "largest (remap apart)", "3.13"); P("LearnedVsRuleWinsCount", str(len(win)), "src/RESULTS_pass5.txt:2-14", "number of such regimes", "6")
    P("LearnedVsRuleRemap", f2(lr_["remap"][0]), "src/RESULTS_pass5.txt (remap)", "learned minus rule under label remap", "14.44"); P("RuleLossDup", f2(abs(lr_["dup"][2])), "src/RESULTS_pass5.txt (dup, rule-proxy)", "loss of the loss rule against naive under repeated images", "1.83")
    for arm, nm, ty in (("m:fem+div", "FemFitted", "0.91"), ("rule:excl:2.0+div", "Rule", "0.94")): (a,), s = rx("src/RESULTS_pass5.txt", [arm, "- proxy", "share of headroom"], r"- proxy\s+([+-]\d+\.\d+)"); P(f"FemNaturalLoss{nm}", a.lstrip("+-"), s, f"loss of {arm} against naive on FEMNIST writers (pp)", ty)
    bq = J("src6/bench_scoring_cnn_cuda0_K6.json"); RR = J("src6/runs6.json"); P("ScoringShareGpuPct", f2(100 * bq["learned_scoring_ms"][0] / 1e3 / RR["round|quality80"], 1), "bench_scoring_cnn_cuda0_K6.json / runs6.json:round|quality80", "learned-signal scoring time as % of a mean round (GPU, K=6)", "1.6", 0.05)
    ms = [S6[k]["measured"] * 100 for k in S6 if k.startswith("C|miss|")]; P("MissMeasuredScaleMin", f2(min(ms), 1), "src6/summary6.json:C|miss|*", "lowest miss rate with measured costs at scale (%)", "5.7", 0.05); P("MissMeasuredScaleMax", f2(max(ms), 1), "src6/summary6.json:C|miss|*", "highest", "8.2", 0.05)
    # ---- testbed confounds
    o = E["AB|contention|obs"]; P("ContentionCpuBefore", f2(o["ws_cpu"]["b"]), "src6/summaryE.json:AB|contention|obs", "CPU-process completion, controlled (s)", "0.25", 0.005); P("ContentionCpuAfter", f2(o["ws_cpu"]["a"]), "same", "contended (s)", "0.67", 0.005); P("ContentionGpuBefore", f2(o["ws_gpu"]["b"]), "same", "GPU-process completion, controlled (s)", "0.08", 0.005); P("ContentionGpuAfter", f2(o["ws_gpu"]["a"]), "same", "contended (s)", "0.63", 0.005)
    P("PhysControlledCostSameSeeds", sg(E["AB|contention|contrast"]["b"]), "src6/summaryE.json:AB|contention|contrast.b", "controlled cost contrast on the 8 seeds shared with the contended run", "+1.33", 0.005)
    lg = __import__("release_inputs").log_text("pass6/logs/postphys.log"); gv = {}
    for m in re.finditer(r"(pi[45]) completion [0-9.]+ train ([0-9.]+)", lg): gv.setdefault(m.group(1), []).append(float(m.group(2)))
    if all(len(v) >= 2 for v in gv.values()) and gv:
        for d, nm in (("pi5", "PiFive"), ("pi4", "PiFour")): P("GovernorCnnPct" + nm, f2(100 * (gv[d][1] / gv[d][0] - 1), 1), "pass6/logs/postphys.log (calibrations gov_perf, gov_ond)", f"CNN job time under ondemand relative to performance, {d} (%)", "1.0" if d == "pi5" else None, 0.05)
    g3 = json.load(open(f"{HOME}/pass6/out/governor_pi3.json")); P("GovernorCnnPctPiThree", f2(100 * (g3["ratio"] - 1), 1), "pass6/out/governor_pi3.json", "same, Pi 3B+ (post hoc, after the power cycle)")
    # ---- skew disagreement: logs of the pass-4 physical episodes
    sk = {}
    for kind in ("physical", "replay"):
        for arm in ("learned3", "proxy"):
            fs = sorted(glob.glob(f"{HOME}/pass4/out/phys/{kind}_skew_{arm}_ep[0-9]*.json")); Js = [json.load(open(f)) for f in fs]; sk[kind, arm] = (st.mean(j["rounds"] for j in Js), st.mean(j["failures"] for j in Js), st.mean(j["elapsed"] / j["rounds"] for j in Js), len(Js), 100 * st.mean(j["auc"] for j in Js))
    TY = {("physical", "learned3"): ("54.5", "2.8", "1.76"), ("replay", "learned3"): ("54.6", "2.1", "1.75")}
    for (kind, arm), v in sk.items():
        nm = ("Devices" if kind == "physical" else "Replay") + ("Signal" if arm == "learned3" else "Naive"); ty = TY.get((kind, arm), (None, None, None)); src = f"pass4/out/phys/{kind}_skew_{arm}_ep*.json ({v[3]} episodes)"
        P("SkewLogRounds" + nm, f2(v[0], 1), src, f"pass-4 skew episodes, {kind}, {arm}: mean rounds per episode", ty[0], 0.05); P("SkewLogFailures" + nm, f2(v[1], 1), src, "mean deadline failures per episode", ty[1], 0.05); P("SkewLogRoundTime" + nm, f2(v[2]), src, "mean time per round (s)", ty[2], 0.005); P("SkewLogTaa" + nm, f2(v[4]), src, "mean TAA (%)")
    BAD.append(("SkewLog*Naive", "sentence gives the signal arm only (54.5/54.6, 2.8/2.1, 1.76/1.75: these agree with the data)", f"naive arm: rounds {sk['physical','proxy'][0]:.1f} (devices) vs {sk['replay','proxy'][0]:.1f} (replay), failures {sk['physical','proxy'][1]:.1f} vs {sk['replay','proxy'][1]:.1f}, time per round {sk['physical','proxy'][2]:.2f} vs {sk['replay','proxy'][2]:.2f} s, TAA {sk['physical','proxy'][4]:.2f} vs {sk['replay','proxy'][4]:.2f}", "pass4/out/phys", "NOT a wrong number: the sentence 'match between devices and replay' holds for the signal arm (where the TAA gap is); in the naive arm the devices had more failures than replay but the same TAA. The sentence should name the arm."))
    # ---- decision times
    g24 = [A["cnn_ordinary|greedy_measured"]["dec_med"]] + [S6[k]["dec_med"] for k in S6 if k.startswith("sys|") and k.endswith("|proxy")]
    P("GreedyDecisionMsMin", f2(min(g24), 1), "familyA.json:systems.cnn_ordinary|greedy_measured and summary6.json:sys|*|proxy (naive greedy, measured costs)", "fastest median greedy decision, 24 clients (ms)", "0.5", 0.05); P("GreedyDecisionMsMax", f2(max(g24), 1), "same", "slowest", "4.5", 0.05)
    gs = [S6[k]["greedy_ms"] for k in S6 if k.startswith("C2|decision|")]; P("GreedyDecisionMsScaleMin", f2(min(gs), 1), "summary6.json:C2|decision|*", "greedy decision at 100-200 clients, min (ms)", "1.5", 0.05); P("GreedyDecisionMsScaleMax", f2(max(gs), 1), "same", "max", "2.8", 0.05)
    cs = [S6[k]["cpsat_ms"] for k in S6 if k.startswith("C2|decision|")]; P("CpsatDecisionMsScaleMin", f"{min(cs):.0f}", "same", "CP-SAT decision at scale, min (ms)", "42", 0.5); P("CpsatDecisionMsScaleMax", f"{max(cs):.0f}", "same", "max (ms)", "140", 0.5)
    P("CpsatDecisionMs", f2(A["cnn_ordinary|cpsat_1round"]["dec_med"], 1), "familyA.json:systems.cnn_ordinary|cpsat_1round", "CP-SAT median decision, 24 clients (ms)", "11.5", 0.05)
    oo = [S6[k]["dec_med"] for k in S6 if k.startswith("sys|") and "oort" in k]; P("OortDecisionMs", f2(st.mean(oo), 1), "summary6.json:sys|*|oort:c0.95:b10", "Oort selector median decision (ms), mean over regimes", "0.7", 0.05)
    (a,), s = rx("src/arcsopt_pass4_report_2026-11-24.md", ["not bitwise reproducible"], r"about ([0-9.]+) pp"); P("GpuReproducibilityPp", a, s, "TAA difference between identical GPU runs (pp, approximate)", "0.5")
    open(f"{D}/numbers_disagreements.md", "w").write("# Typed literals in main.tex that disagree with the data (generated by data/make_numbers.py)\n\n| macro | typed in main.tex | from the data | source | meaning |\n|---|---|---|---|---|\n" + "".join(f"| `\\res{n}` | {t} | {a} | {s} | {w} |\n" for n, t, a, s, w in BAD) + ("\nNone.\n" if not BAD else ""))
    open(f"{D}/literal_macro_map.md", "w").write("# Literal numbers of WRITING_NOTES.md section 7 and their macros (generated by data/make_numbers.py)\n\nNo macro on purpose: layout lengths (`\\tabcolsep`, `\\columnwidth` fractions), the test thresholds `p<0.05` and `p<0.001`, and `88.85` (a number quoted from another paper).\n\n| literal in main.tex | macro | value from the data | source | meaning |\n|---|---|---|---|---|\n" + "".join(f"| {t if t is not None else '(new)'} | `\\res{n}` | {v} | {s_} | {w} |\n" for n, t, v, s_, w in MAP))
    return BAD
