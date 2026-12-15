"""Macros and table for the selection-rule study (SELECT_v1, analysis plan data/prereg/ANALYSIS_v1_heldout.md) and for hardware run D
(called by make_numbers.py). All values from data/src6 and data/prereg. POST HOC study."""
import json, os
D = os.path.dirname(os.path.abspath(__file__)); NEW = []
def J(f): return json.load(open(f"{D}/{f}")) if os.path.exists(f"{D}/{f}") else None
FN = dict(margin_nom="MarginNominal", margin_bench="MarginBench", margin_prof="MarginProfiled", margin_meas="MarginMeasured", margin_ewma="MarginEwma", margin_pewma="MarginProfileEwma", margin_pp90="MarginProfileQuantile", meas_sf="SpeedFilterMeasured", bench_sf="SpeedFilterBench", meas_dp="PenaltyMeasured", bench_dp="PenaltyBench", meas_cf="FloorMeasured", meas_quota="QuotaOnMargin", meas_dp_quota="QuotaOnPenalty")
FT = dict(margin_nom="margin, nominal", margin_bench="margin, benchmark", margin_prof="margin, profiled", margin_meas="margin, measured", margin_ewma="margin, EWMA", margin_pewma="margin, profile + EWMA", margin_pp90="margin, running percentile", meas_sf="speed filter, measured", bench_sf="speed filter, benchmark", meas_dp="duration penalty, measured", bench_dp="duration penalty, benchmark", meas_cf="coverage floor, measured", meas_quota="quota on 50\\% margin", meas_dp_quota="quota on duration penalty 4")
def setting(a):
    f = a.split(":"); o = f[3:]; t = []
    for x in o:
        if x.startswith("sf"): t.append(f"filter {x[2:]}")
        elif x.startswith("dp"): t.append(f"penalty {x[2:]}")
        elif x.startswith("cf"): t.append(f"floor {x[2:]}")
        elif x.startswith("pq"): t.append(f"quota {x[2:]}")
    return ", ".join([f"{f[2]}\\%"] + t)
def run(put):
    def P(n, v, s, w): put(n, v, s, w); NEW.append((n, str(v), s, w))
    sg = lambda x, n=2: f"{x:+.{n}f}".replace("-", "$-$").replace("+", "$+$"); neg = lambda x, n=2: f"{x:.{n}f}".replace("-", "$-$"); pv = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"; ci = lambda v, k=2: "--" if v is None else f"{sg(v['mean'], k)} [{neg(v['lo'], k)},\\,{neg(v['hi'], k)}]"
    def CI(n, v, s, w, k=2): P(n, sg(v["mean"], k), s, w + " (mean)"); P(n + "Lo", neg(v["lo"], k), s, w + " (lower 95% bound)"); P(n + "Hi", neg(v["hi"], k), s, w + " (upper 95% bound)"); P(n + "CI", f"[{neg(v['lo'], k)},\\,{neg(v['hi'], k)}]", s, w + " (95% interval)")
    for wl, WN in (("cnn", "Cnn"), ("resnet", "Resnet")):
        S = J(f"prereg/SELECT_v1_{wl}.json"); Hh = J(f"src6/select_heldout_{wl}.json")
        if S:
            P(f"Sel{WN}Sha", open(f"{D}/prereg/SELECT_v1_{wl}.sha256").read()[:16], f"prereg/SELECT_v1_{wl}.sha256", "first 16 hex digits of the freeze"); P(f"Sel{WN}DevSeeds", str(len(S["development"]["seeds"])), f"prereg/SELECT_v1_{wl}.json", "development seeds used by the selection rule")
            for fam, v in S["selected"].items():
                for ch, cn in (("constrained", "Con"), ("unconstrained", "Unc")):
                    a = v[ch]; P(f"Sel{WN}{FN[fam]}{cn}Setting", setting(a) if a else "none passes", f"prereg/SELECT_v1_{wl}.json:selected.{fam}.{ch}", f"{ch} choice, {FT[fam]} (DEVELOPMENT selection)".replace("\\", ""))
                    if a:
                        t = S["development"]["table"][fam][a]
                        for p_, pn in (("normal", "Normal"), ("skew", "Corr")): P(f"Sel{WN}{FN[fam]}{cn}Dev{pn}Taa", f"{t[p_]['taa']:.1f}", f"prereg/SELECT_v1_{wl}.json", f"development TAA, {ch} choice, {p_} partition")
            for p_, pn in (("normal", "Normal"), ("skew", "Corr")): P(f"Sel{WN}BaselineDev{pn}Taa", f"{S['baseline'][p_]['taa']:.1f}", f"prereg/SELECT_v1_{wl}.json", f"development TAA of measured 5%, {p_} partition")
        if Hh:
            rows = []; src = f"src6/select_heldout_{wl}.json (POST HOC; ANALYSIS_v1)"
            for fam, arms in Hh["families"].items():
                for a, c in arms.items():
                    for p_, pn in (("normal", "Normal"), ("correlated", "Corr")):
                        if p_ not in c: continue
                        x = c[p_]; cn = "Con" if S["selected"][fam]["constrained"] == a else "Unc"; nm = f"Sel{WN}{FN[fam]}{cn}{pn}"; w = f"{FT[fam]}, {setting(a)}, {p_} partition, minus measured 5%".replace("\\", "")
                        CI(nm + "Taa", x["taa"], src, "TAA: " + w); P(nm + "TaaHolmP", pv(x["taa_p_holm"]), src, "Holm p within the family: " + w); CI(nm + "FinalAcc", x["final"], src, "final accuracy: " + w, 1); CI(nm + "WorstClass", x["worst_class"], src, "worst class: " + w, 1); CI(nm + "WorstThree", x["worst3"], src, "mean of 3 worst classes: " + w, 1)
                        if x["slow_class"]: CI(nm + "SlowClass", x["slow_class"], src, "slow-tier classes: " + w, 1)
                        P(nm + "GainVerdict", x["gain"], src, "verdict on TAA: " + w); P(nm + "ProtectionVerdict", x["protection"], src, "verdict on class protection: " + w); P(nm + "SlowTierJobShare", f"{x['slow_tier_job_share']:.0f}", src, "share of jobs on the slowest tier (%): " + w); P(nm + "NeverData", f"{x['data_never_selected']:.0f}", src, "data on never-selected clients (%): " + w)
                        rows.append(f"{FT[fam]} & {setting(a)} & {'c' if cn == 'Con' else 'u'}{'=u' if S['selected'][fam]['constrained'] == S['selected'][fam]['unconstrained'] else ''} & {'normal' if p_ == 'normal' else 'corr.'} & {ci(x['taa'])} & {ci(x['final'], 1)} & {ci(x['worst_class'], 1)} & {ci(x['slow_class'] if x['slow_class'] else x['worst3'], 1)}{'' if x['slow_class'] else '$^\\ast$'} & {x['gain']}; {x['protection']} \\\\")
            P(f"Sel{WN}CandidateRules", str(sum(1 for f in Hh["families"].values() for c in f.values() if c.get("candidate_rule"))), src, "settings that keep the gain (normal partition) AND protect the slow tier (correlated partition)")
            open(f"{D}/tab_select_{wl}.tex", "w").write(f"% generated by data/make_numbers.py (POST HOC; ANALYSIS_v1_heldout; {'20 held-out seeds' }). Paired differences against the measured estimator at 5% margin, 95% t intervals. Columns: family; setting; c = constrained choice, u = unconstrained; partition; TAA; final accuracy; worst-class accuracy; slow-tier classes (* = mean of the 3 worst classes, normal partition); verdicts\n" + "\n".join(rows) + "\n")
    Dd = J("src6/hwD_summary.json")
    if Dd:
        src = "src6/hwD_summary.json (devices; addendum D " + Dd["addendum"][:16] + ")"; P("HwSigMargin", str(Dd["margin"]), src, "deadline margin (%) of all three arms, from SELECT_v1_cnn")
        for k, kn in (("oort", "Oort"), ("learned", "Learned"), ("rule", "Rule")): a = Dd["arms"][k]; P(f"HwSig{kn}Taa", f"{a['taa']:.2f}", src, f"TAA on the devices, {k}, 12 episodes"); P(f"HwSig{kn}Miss", f"{a['miss_pct']:.1f}", src, f"miss rate (%), {k}"); P(f"HwSig{kn}FinalAcc", f"{a['final']:.1f}", src, f"final accuracy, {k}"); P(f"HwSig{kn}ReplayTaa", f"{a['replay_taa']:.2f}", src, f"replay prediction of TAA, {k}")
        for k, kn in (("learned-oort", "LearnedMinusOort"), ("rule-oort", "RuleMinusOort"), ("learned-rule", "LearnedMinusRule")):
            c = Dd["contrasts"][k]; CI(f"HwSig{kn}", c, src, f"TAA difference {k} on the devices, 12 pairs ({c['role']})"); P(f"HwSig{kn}P", pv(c["p"]), src, "raw p"); P(f"HwSig{kn}Replay", sg(c["replay_mean"]), src, "replay prediction of the difference")
            if "p_holm" in c: P(f"HwSig{kn}HolmP", pv(c["p_holm"]), src, "Holm p over the two primary tests")
        for k, kn in (("oort", "Oort"), ("learned", "Learned"), ("rule", "Rule")): CI(f"HwSig{kn}ReplayMinusDevice", Dd["arms"][k]["replay_minus_device"], src, f"replay minus devices, TAA, {k}, paired by episode")
        CI("HwSigReplayMinusDevice", Dd["replay_minus_device_all_arms"], src, "replay minus devices, TAA, mean of the three arms per episode, 12 episodes")
        P("HwSigRuleMinusOortVerdict", Dd["contrasts"]["rule-oort"]["verdict"], src, "fixed wording for the low-power endpoint")
    Mm = J("src6/mechanism_summary.json")
    if Mm:
        src = "src6/mechanism_summary.json (held-out CNN runs, from existing logs)"; S = J("prereg/SELECT_v1_cnn.json"); NM = {"est:meas:5": ("BaselineFive", "measured, 5\\% margin"), "est:nom:5": ("NominalFive", "nominal, 5\\% margin")}
        for fam, v in S["selected"].items():
            for ch, cn in (("constrained", "Con"), ("unconstrained", "Unc")):
                if v[ch] and v[ch] not in NM: NM[v[ch]] = (FN[fam] + cn, f"{FT[fam]}, {setting(v[ch])}")
        for b, bn, bt in (("est:meas:50:pq", "QuotaOnMargin", "quota on 50\\% margin"), ("est:meas:5:dp4:pq", "QuotaOnPenalty", "quota on duration penalty 4")):
            for r, rn in (("0.25", "Quarter"), ("1", "Full")): NM.setdefault(b + r, (bn + rn, f"{bt}, strength {r}"))
        NM.setdefault("est:meas:5:dp4", ("PenaltyFourBase", "duration penalty 4, no quota")); rows = []
        for a_, (nm, tx) in NM.items():
            for pn, pc in (("normal", "Normal"), ("correlated", "Corr")):
                v = Mm.get(f"{a_}|{pn}")
                if not v: continue
                w = f"{tx}, {pn} partition".replace("\\", ""); P(f"Mech{nm}{pc}SlowOnTimeShare", f"{v['ontime_share']:.1f}", src, "picked AND on time: for each slow-tier client, rounds in which it was selected and its upload met the deadline, divided by all rounds of the episode; mean over slow-tier clients and seeds (%): " + w); P(f"Mech{nm}{pc}SlowPickedShare", f"{v['picked_share']:.1f}", src, "picked (selection alone, on time or late): rounds in which the client was selected divided by all rounds of the episode; mean over slow-tier clients and seeds (%): " + w); P(f"Mech{nm}{pc}SlowJobShare", f"{v['job_share']:.0f}", src, "share of all jobs given to the slow tier (%): " + w); P(f"Mech{nm}{pc}OtherClassAcc", f"{v['other_class']:.1f}", src, "final accuracy on the classes not tied to the slow tier (all classes in the normal partition): " + w)
                if v["slow_class"] is not None: P(f"Mech{nm}{pc}SlowClassAcc", f"{v['slow_class']:.1f}", src, "final accuracy on the two slow-tier classes: " + w)
                rows.append(f"{tx} & {'normal' if pn == 'normal' else 'corr.'} & {v['picked_share']:.1f} & {v['ontime_share']:.1f} & {v['job_share']:.0f} & {v['data_share']:.0f} & {v['taa']:.2f} & {'--' if v['slow_class'] is None else format(v['slow_class'], '.1f')} & {v['other_class']:.1f} \\\\")
        open(f"{D}/tab_participation.tex", "w").write("% generated by data/make_numbers.py from existing held-out CNN logs (20 seeds; POST HOC). Columns: arm; partition; share of rounds a slow-tier client is picked (%); picked and on time (%); share of all jobs on the slow tier (%); share of data on the slow tier (%); TAA; final accuracy on the two slow-tier classes; final accuracy on the other classes\n" + "\n".join(rows) + "\n")
        A = Mm.get("_assoc")
        if A: P("MechCorrSlowClassVsOnTime", f"{A['r_slow']:.2f}", src, f"Pearson correlation ACROSS {A['arms']} ARM MEANS (correlated partition; each arm = mean over 20 seeds; not across clients or seeds) between slow-client on-time share and final slow-tier class accuracy"); P("MechCorrOtherClassVsOnTime", f"{A['r_other']:.2f}".replace("-", "$-$"), src, "the same for the other classes"); P("MechSlowClassSlope", f"{A['slope_slow_pts_per_pt']:.2f}", src, "least-squares slope: points of slow-tier class accuracy per point of on-time share"); P("MechSlowClassMin", f"{A['slow_min']:.1f}", src, "lowest slow-tier class accuracy over arms"); P("MechSlowClassMax", f"{A['slow_max']:.1f}", src, "highest slow-tier class accuracy over arms"); P("MechOtherClassMin", f"{A['other_min']:.1f}", src, "lowest other-class accuracy over arms"); P("MechOtherClassMax", f"{A['other_max']:.1f}", src, "highest other-class accuracy over arms"); P("MechArms", str(A["arms"]), src, "arms in the association")
        for pn, pc in (("normal", "Normal"), ("correlated", "Corr")):
            v = Mm.get(f"_margin50_minus_5|{pn}") or {}
            if "slow_class" in v: CI(f"MechMarginFiftyMinusFive{pc}SlowClass", v["slow_class"], src, f"final accuracy on the two slow-tier classes, measured estimator, 50% margin minus 5% margin, paired over 20 seeds, {pn} partition", 1)
            if "other_class" in v: CI(f"MechMarginFiftyMinusFive{pc}OtherClass", v["other_class"], src, f"final accuracy on the other classes (all classes in the normal partition), 50% margin minus 5% margin, paired over 20 seeds, {pn} partition", 1)
        for run_, rn in (("tight_bench", ""), ("tight3", "RunE")):
            B = Mm.get(f"_fig1b|{run_}")
            if not B: continue
            O, Md = B["observed"], B["model_assisted"]; src = f"src6/mechanism_summary.json:_fig1b|{run_} (devices, ResNet-18, RPi 3B+ jobs admitted by the benchmark estimator under injected load; rows in data/fig1b_hw.csv; provenance in data/fig1b_hw_provenance.md)"; pre = "FigOneBHw" + rn
            for n_, k_, d_, w_ in (("Jobs", "jobs", 0, "OBSERVED: admitted RPi 3B+ jobs"), ("LateJobs", "late", 0, "OBSERVED: jobs late (upload not complete when the round closed at the deadline; server's failed list)"), ("OnTimeJobs", "on_time", 0, "OBSERVED: jobs on time"), ("LatePct", "late_pct", 1, "OBSERVED: share late (%)"), ("LateLoggedJobs", "late_with_logged_completion", 0, "OBSERVED: late jobs whose completion was still logged (just after the deadline)"), ("OnTimeMeanTime", "on_time_completion_mean_s", 1, "OBSERVED: mean completion time of the on-time jobs (s)"), ("Deadline", "deadline_s", 0, "deadline (s)"), ("BenchPredicted", "benchmark_predicted_s", 1, "benchmark-predicted job time (s): FLOPs-scaled benchmark + payload over median bandwidth (computed, same for every job)"), ("LateJobsHighLoad", "late_load_ge2", 0, "OBSERVED: late jobs among those at load factor >= 2"), ("JobsHighLoad", "jobs_load_ge2", 0, "OBSERVED: jobs at load factor >= 2"), ("LateJobsLowLoad", "late_load_lt2", 0, "OBSERVED: late jobs among those at load factor < 2"), ("JobsLowLoad", "jobs_load_lt2", 0, "OBSERVED: jobs at load factor < 2"), ("MeanLoadFactor", "mean_load_factor", 2, "mean injected load factor (calibrated level of the round)")):
                if O.get(k_) is not None: P(pre + n_, f"{O[k_]:.{d_}f}", src, w_)
            for n_, k_, d_, w_ in (("ModelMeanTime", "mean_time_s", 1, "MODEL-ASSISTED (not a measured mean): mean job time (s) with late jobs without a logged completion at the calibrated model's expected completion"), ("ModelGap", "gap_s", 1, "MODEL-ASSISTED: mean gap to the benchmark prediction (s)"), ("ModelLoadExplained", "load_explained_s", 1, "MODEL-ASSISTED: part of the gap attributed to the injected load (s) = (load factor - 1) x unloaded training time"), ("ModelOther", "other_s", 1, "MODEL-ASSISTED: rest of the gap (s)"), ("ModelLoadSharePct", "load_share_pct", 0, "MODEL-ASSISTED attribution (not measured): share of the gap attributed to load (%)"), ("BenchErrorUnloaded", "benchmark_error_unloaded_s", 1, "benchmark error on the profiled unloaded training time (s)"), ("ModelCheck", "model_minus_observed_on_logged_jobs_s", 1, "model's expected completion minus observed completion on the jobs with a logged time (s)"), ("ModelTimeJobs", "jobs_with_model_time", 0, "jobs whose time comes from the model")):
                if Md.get(k_) is not None: P(pre + n_, f"{Md[k_]:.{d_}f}", src, w_)
    Hm = J("src6/harm_summary_cnn.json"); Hh = J("src6/select_heldout_cnn.json")
    if Hm:
        src = "src6/harm_summary_cnn.json (SECONDARY; ANALYSIS_v1_addendum_harm; CNN, 20 held-out seeds)"; BN = dict(margin50=("QuotaOnMargin", "quota on 50\\% margin"), penalty4=("QuotaOnPenalty", "quota on duration penalty 4")); RN = {"0": "Zero", "0.25": "Quarter", "0.5": "Half", "1": "Full"}; PN = dict(normal="Normal", correlated="Corr"); rows = []
        for k, v in Hm["curve"].items():
            b, r, pn = k.split("|"); nm = f"Curve{BN[b][0]}{RN[r]}{PN[pn]}"; w = f"{BN[b][1]}, strength {r}, {pn} partition, minus measured 5% (SECONDARY{'; primary arm' if r == '0.5' else ''})".replace("\\", ""); vb = v["vs_baseline"]
            CI(nm + "Taa", vb["taa"], src, "TAA: " + w); CI(nm + "FinalAcc", vb["final"], src, "final accuracy: " + w, 1); CI(nm + "Protection", vb["protection"], src, ("slow-tier classes: " if pn == "correlated" else "mean of 3 worst classes: ") + w, 1)
            t3 = Hm["three_level"].get(f"{'est:meas:50' if b == 'margin50' else 'est:meas:5:dp4'}{'' if r == '0' else ':pq' + r}|{pn}"); h = Hm["harm_reduction"].get(k)
            if t3: P(nm + "ThreeLevel", t3["wording"], src, "three-level wording (secondary column): " + w)
            if h:
                CI(nm + "ProtectionVsBase", h["protection"], src, f"quota minus its own base ({h['status'].upper()}): " + w.replace(", minus measured 5%", ""), 1); CI(nm + "TaaVsBase", h["taa"], src, f"TAA, quota minus its own base ({h['status']}): " + w.replace(", minus measured 5%", "")); P(nm + "HarmReduction", h["wording"], src, f"wording ({h['status']})"); P(nm + "Status", h["status"], src, "exploratory or confirmatory under the addendum")
                if "share_of_loss_removed" in h: x = h["share_of_loss_removed"]; P(nm + "LossRemovedPct", f"{100 * x['mean']:.0f}", src, "DESCRIPTIVE: share of the base's slow-tier loss removed (%), from means"); P(nm + "LossRemovedPctCI", f"[{100 * x['lo']:.0f},\\,{100 * x['hi']:.0f}]", src, "percentile bootstrap interval over seeds")
            rows.append(f"{BN[b][1]} & {r} & {'normal' if pn == 'normal' else 'corr.'} & {ci(vb['taa'])} & {ci(vb['final'], 1)} & {ci(vb['protection'], 1)} & {ci(h['protection'], 1) if h else '--'} & {t3['wording'] if t3 else '--'} \\\\")
        open(f"{D}/tab_quota_curve.tex", "w").write("% generated by data/make_numbers.py (SECONDARY; ANALYSIS_v1_addendum_harm; CNN, 20 held-out seeds; strength 0.5 is the primary arm, its contrasts against the base are exploratory; 0.25 and 1.0 confirmatory). Columns: base; quota strength (x data share); partition; TAA minus measured 5%; final accuracy minus measured 5%; slow-tier classes (corr.) or mean of 3 worst classes (normal) minus measured 5%; the same minus the own base; three-level wording\n" + "\n".join(rows) + "\n")
        for k, v in Hm["trend"].items():
            b, pn, m = k.split("|"); CI(f"Trend{BN[b][0]}{PN[pn]}{dict(taa='Taa', final='FinalAcc', protection='Protection')[m]}", v, src, f"mean per-seed least-squares slope per unit of quota strength (0 to 1), {m}, {BN[b][1]}, {pn} partition; a linear summary, not a claim about each step".replace("\\", ""), 2 if m == "taa" else 1)
        S = J("prereg/SELECT_v1_cnn.json")
        for fam, v in S["selected"].items():
            for ch, cn in (("constrained", "Con"), ("unconstrained", "Unc")):
                for pn in PN:
                    t3 = Hm["three_level"].get(f"{v[ch]}|{pn}") if v[ch] else None
                    if t3: P(f"SelCnn{FN[fam]}{cn}{PN[pn]}ThreeLevel", t3["wording"], src, f"three-level wording (secondary; reported after the primary verdict): {FT[fam]}, {ch}, {pn}".replace("\\", "")); P(f"SelCnn{FN[fam]}{cn}{PN[pn]}HarmShown", "yes" if t3["hi"] < 0 else "no", src, "indicator: upper bound of the class-protection difference < 0"); P(f"SelCnn{FN[fam]}{cn}{PN[pn]}ProtectionShown", "yes" if t3["lo"] >= -2 else "no", src, "indicator: lower bound >= -2")
        Pr = Hm.get("precision")
        if Pr:
            for k, v in Pr["values"].items(): b, r, _ = k.split("|"); nm = f"Precision{BN[b][0]}{RN[r]}"; P(nm + "Sd", f"{v['sd']:.1f}", src, "SD of the paired slow-tier difference (correlated partition, 20 seeds)"); P(nm + "HalfWidth", f"{v['half_width_now']:.1f}", src, "95% half-width with 20 seeds"); P(nm + "SeedsNeeded", str(v["seeds_for_half_width_2"]), src, "seeds for a half-width of 2 points"); P(nm + "MachineHours", f"{v['machine_hours_at_observed_rate']:.1f}", src, "replay machine hours for arm + baseline at the observed rate")
            open(f"{D}/precision_slowtier.md", "w").write("# Precision of the slow-tier class metric (generated by data/make_numbers.py from src6/harm_summary_cnn.json)\n\nCorrelated partition, CNN, paired difference against measured 5%, 20 held-out seeds (9800-9819).\n\n| arm | point estimate | SD of paired difference | 95% half-width now | seeds for half-width 2 | episodes (arm + baseline) | machine hours |\n|---|---|---|---|---|---|---|\n" + "".join(f"| {BN[k.split('|')[0]][1].replace(chr(92), '')}, strength {k.split('|')[1]} | {v['point_estimate']:+.1f} | {v['sd']:.1f} | {v['half_width_now']:.1f} | {v['seeds_for_half_width_2']} | {v['episodes']} | {v['machine_hours_at_observed_rate']:.1f} |\n" for k, v in Pr["values"].items()) + f"\nMachine time: {Pr['seconds_per_cnn_episode_wall']:.1f} s wall per CNN episode, {Pr['note']}.\n\nDecision rule (fixed before the readout): confirm a strength whose correlated slow-tier point estimate is >= -2 with TAA gain > 0, if under about 48 h. Qualifying: " + ("; ".join(Hm.get("qualifies_for_confirmation", [])) or "none") + ". Confirmation preregistered in data/prereg/ANALYSIS_v2_confirm.md (240 fresh seeds 30000-30239, both bases at strength 1.0, 2,880 episodes, about 3-4 hours).\n")
    if Hh and Hh.get("fixed_margin"):
        src = "src6/select_heldout_cnn.json:fixed_margin (SECONDARY; fixed margin, no selection; 20 held-out seeds)"; KN = dict(nom="Nominal", bench="Bench", prof="Profiled", ewma="Ewma", pewma="ProfileEwma", pp90="ProfileQuantile"); LN = dict(ordinary_L0="LoadZero", ordinary="LoadOne", ordinary_L20="LoadTwo"); MN = {"5": "Five", "10": "Ten"}; rows = {}
        for k, v in Hh["fixed_margin"].items():
            m, r, e = k.split("|"); nm = f"FixedMargin{MN[m]}{LN[r]}MeasuredMinus{KN[e]}"; CI(nm, v["taa"], src, f"TAA, measured minus {e} at the same fixed {m}% margin, {r}"); P(nm + "HolmP", pv(v["taa_p_holm"]), src, "Holm p over the six contrasts of this margin and load level"); CI(nm + "FinalAcc", v["final"], src, f"final accuracy, measured minus {e}, {m}% margin, {r}", 1); CI(nm + "WorstThree", v["worst3"], src, f"mean of 3 worst classes, measured minus {e}, {m}% margin, {r}", 1)
            rows.setdefault((m, r), {})[e] = v
        open(f"{D}/tab_fixed_margin.tex", "w").write("% generated by data/make_numbers.py (SECONDARY; fixed margin, no selection; CNN, 20 held-out seeds). TAA of the measured estimator minus each other estimator at the same margin, 95% t interval; dagger = Holm p < 0.05 within the row. Columns: margin; load level; nominal; benchmark; profiled; EWMA; profile + EWMA; running percentile\n" + "\n".join(f"{m}\\% & {dict(ordinary_L0='0', ordinary='1', ordinary_L20='2')[r]} & " + " & ".join(ci(rows[(m, r)][e]["taa"]) + ("$^\\dagger$" if rows[(m, r)][e]["taa_p_holm"] < 0.05 else "") for e in KN) + " \\\\" for (m, r) in rows) + "\n")
    Hr = J("src6/harm_summary_resnet.json")
    if Hr:
        src = "src6/harm_summary_resnet.json (SECONDARY, confirmatory; ResNet-18, 20 held-out seeds; settings from three development seeds: lower confidence)"
        for k, h in Hr["harm_reduction"].items():
            b, r, pn = k.split("|"); nm = f"HarmResnet{dict(margin50='QuotaOnMargin', penalty4='QuotaOnPenalty')[b]}{dict(normal='Normal', correlated='Corr')[pn]}"; w = f"ResNet-18, quota {r} on {b}, {pn} partition"
            CI(nm + "ProtectionVsBase", h["protection"], src, "class protection, quota minus its own base: " + w, 1); CI(nm + "TaaVsBase", h["taa"], src, "TAA, quota minus its own base: " + w); P(nm + "Wording", h["wording"], src, "harm-reduction wording: " + w); CI(nm + "BaseProtection", h["base_loss"], src, "class protection of the base minus measured 5%: " + w, 1)
        for k, v in Hr["three_level"].items():
            a_, pn = k.split("|"); S = J("prereg/SELECT_v1_resnet.json")
            for fam, sv in S["selected"].items():
                for ch, cn in (("constrained", "Con"), ("unconstrained", "Unc")):
                    if sv[ch] == a_: P(f"SelResnet{FN[fam]}{cn}{dict(normal='Normal', correlated='Corr')[pn]}ThreeLevel", v["wording"], src, f"three-level wording (secondary): {FT[fam]}, {ch}, {pn}".replace("\\", ""))
    E = J("src6/hwE_closure.json")
    if E: P("HwRunECompletedSeeds", str(E["completed_seeds"]), "src6/hwE_closure.json", "hardware run E: seeds completed before the run was closed as incomplete (no result is reported from them)"); P("HwRunEPlannedSeeds", str(E["planned_seeds"]), "src6/hwE_closure.json", "hardware run E: seeds planned")
    Cf = J("src6/confirm_v2_summary.json")
    if Cf:
        src = "src6/confirm_v2_summary.json (CONFIRMATION, ANALYSIS_v2_confirm " + Cf["analysis"][:16] + "; 240 fresh seeds 30000-30239; not pooled with the 20 held-out seeds)"; rows = []
        P("ConfirmSeeds", "240", src, "fresh seeds of the confirmation"); P("ConfirmEpisodes", str(Cf["files"]), src, "episodes of the confirmation"); P("ConfirmVerdict", "confirmed" if Cf["confirmed"] else "not confirmed", src, "frozen verdict for the primary arm: protects the slow tier (correlated) AND keeps the gain (normal)")
        for role, rn, tx in (("primary", "Primary", "quota 1.0 on 50\\% margin (primary)"), ("secondary", "Secondary", "quota 1.0 on duration penalty 4 (secondary)")):
            for pn, pc in (("correlated", "Corr"), ("normal", "Normal")):
                c = Cf["arms"][role][pn]; nm = f"Confirm{rn}{pc}"; w = f"{tx}, {pn} partition, minus measured 5%, 240 fresh seeds".replace("\\", "")
                CI(nm + "Taa", c["taa"], src, "TAA: " + w); P(nm + "TaaHolmP", pv(c["taa_p_holm"]), src, "Holm p over the two arms: " + w); CI(nm + "FinalAcc", c["final"], src, "final accuracy: " + w, 1); CI(nm + "WorstClass", c["worst_class"], src, "worst class: " + w, 1); CI(nm + "WorstThree", c["worst3"], src, "mean of 3 worst classes: " + w, 1)
                if c["slow_class"]: CI(nm + "SlowClass", c["slow_class"], src, "slow-tier classes: " + w, 1); P(nm + "SlowClassLevel", f"{c['arm_mean']['slow_class']:.1f}", src, "slow-tier class accuracy of the arm"); P(nm + "SlowClassBaselineLevel", f"{c['baseline_mean']['slow_class']:.1f}", src, "slow-tier class accuracy of measured 5%")
                P(nm + "GainVerdict", c["gain"], src, "frozen verdict on TAA: " + w); P(nm + "ProtectionVerdict", c["protection"], src, "frozen verdict on class protection: " + w); P(nm + "ThreeLevel", c["three_level"], src, "three-level wording (second column): " + w)
                rows.append(f"{tx} & {'corr.' if pn == 'correlated' else 'normal'} & {ci(c['taa'])} & {ci(c['final'], 1)} & {ci(c['worst_class'], 1)} & {ci(c['worst3'], 1)} & {ci(c['slow_class'], 1) if c['slow_class'] else '--'} & {c['gain']}; {c['protection']} \\\\")
        open(f"{D}/tab_confirm.tex", "w").write("% generated by data/make_numbers.py (CONFIRMATION; ANALYSIS_v2_confirm; CNN; 240 fresh seeds 30000-30239; paired differences against measured 5%, 95% t intervals). Columns: arm; partition; TAA; final accuracy; worst class; mean of 3 worst classes; slow-tier classes; frozen verdicts\n" + "\n".join(rows) + "\n")
    Bk = J("src6/backlog_summary.json")
    if Bk:
        import re
        W = {"late": "Late", "cnn": "Cnn", "resnet": "Resnet", "stale-drop": "StaleMinusDrop", "partial-drop": "PartialMinusDrop", "proxy": "Measured", "proxy_at_nominal": "Nominal", "proxy_at_bench20": "Bench", "measured-nominal": "MeasuredMinusNominal", "measured-bench20": "MeasuredMinusBench", "drop": "Drop", "stale": "Stale", "partial": "Partial", "ppo": "Ppo", "cnn_ordinary": "CnnOrdinary", "duty_A": "DutyA", "ppo_ent-greedy": "EntropyMinusGreedy", "ppo_long-greedy": "LongMinusGreedy", "q0.40": "QFourZero", "q0.45": "QFourFive", "cpsat_1round-greedy": "CpsatMinusGreedy", "planner_H6-greedy": "PlannerMinusGreedy", "tuned_bo-greedy": "BoMinusGreedy", "tuned_nsga-greedy": "NsgaMinusGreedy", "tuned_pso-greedy": "PsoMinusGreedy", "greedy_simple-greedy": "NominalGreedyMinusGreedy", "layers": "Layers", "m5": "MarginFive", "m10": "MarginTen", "m50": "MarginFifty", "learned-oort": "LearnedMinusOort", "rule-oort": "RuleMinusOort", "fltrust-oort": "FltrustMinusOort", "no_signal-oort": "NoSignalMinusOort", "learned-rule": "LearnedMinusRule", "pooled10": "Pooled", "cpsat-greedy": "CpsatMinusGreedy", "ordinary": "Ordinary", "greedy m10-m5": "GreedyMarginTenMinusFive", "greedy m50-m5": "GreedyMarginFiftyMinusFive"}
        rows = []
        for k, v in Bk.items():
            if k.startswith("_"): continue
            parts = k.split("|"); assert all(x in W for x in parts), k; nm = "Bk" + "".join(W[x] for x in parts); src = f"src6/backlog_summary.json:{k} (POST HOC; replay; 20 held-out seeds; Holm within group {v['group']})"
            CI(nm, v, src, "TAA difference, paired by seed"); P(nm + "HolmP", pv(v["p_holm"]), src, "Holm p"); P(nm + "Helps", "yes" if v["helps"] and v["p_holm"] < 0.05 else "no", src, "1.0-point rule with Holm"); P(nm + "TaaA", f"{v['a_taa']:.2f}", src, "TAA of the first arm"); P(nm + "TaaB", f"{v['b_taa']:.2f}", src, "TAA of the second arm")
            if v["a_final"] == v["a_final"]: P(nm + "FinalA", f"{v['a_final']:.1f}", src, "final accuracy of the first arm"); P(nm + "FinalB", f"{v['b_final']:.1f}", src, "final accuracy of the second arm"); P(nm + "MissA", f"{v['a_miss']:.1f}", src, "miss rate of the first arm (%)"); P(nm + "MissB", f"{v['b_miss']:.1f}", src, "miss rate of the second arm (%)")
            rows.append(f"{k.replace('|', ' / ').replace('_', chr(92) + '_')} & {ci(v)} & {pv(v['p_holm'])} & {v['a_taa']:.2f} & {v['b_taa']:.2f} \\\\")
        open(f"{D}/tab_backlog.tex", "w").write("% generated by data/make_numbers.py (POST HOC; replay; held-out seeds). Columns: contrast (group / setting / first minus second arm / regime); TAA difference with 95% t interval; Holm p within the group; TAA of the first arm; TAA of the second arm\n" + "\n".join(rows) + "\n")
    Hx = J("src6/handoff_extra.json")
    if Hx:
        src = "src6/handoff_extra.json (from existing held-out logs, 20 seeds; final-model, arm-level)"
        for k, v in Hx.items():
            if not k.startswith("participation|"): continue
            _, wl, pn, arm = k.split("|"); nm = f"Mech{dict(cnn='Cnn', resnet='Resnet')[wl]}{dict(est_meas_5='Baseline', est_meas_50='MarginFifty')[arm]}{dict(correlated='Corr', normal='Normal')[pn]}"; w = f"{wl}, measured estimator at {arm.split('_')[-1]}% margin, {pn} partition"
            P(nm + "SlowPicksPerEpisode", f"{v['slow_tier_picks_per_episode_tier_total']:.1f}", src, f"jobs given to the slow tier per episode, TIER TOTAL (all {v['slow_clients']} slow clients together; not per client): " + w); P(nm + "SlowOnTimePerEpisode", f"{v['slow_tier_on_time_per_episode_tier_total']:.2f}", src, "of those, jobs on time per episode (tier total): " + w)
            P(nm + "SlowLateShare", f"{v['late_share_of_selected_slow_jobs_pct']:.0f}", src, "late share AMONG SELECTED slow-tier jobs (%), pooled over episodes: " + w); P(nm + "SlowPickedShareOfRounds", f"{v['picked_share_of_rounds_per_slow_client_pct']:.1f}", src, "share of all rounds in which a slow client is picked (%), mean over slow clients and seeds: " + w); P(nm + "SlowOnTimeShareOfRounds", f"{v['on_time_share_of_rounds_per_slow_client_pct']:.2f}", src, "share of all rounds in which a slow client is picked AND on time (%): " + w); P(nm + "RoundsPerEpisode", f"{v['rounds_per_episode']:.1f}", src, "rounds per episode: " + w); P(nm + "SlowClients", str(v["slow_clients"]), src, "slow-tier clients")
            if v["slow_class_acc"] is not None: P(nm + "SlowClassAcc", f"{v['slow_class_acc']:.1f}", src, "final accuracy on the two slow-tier classes: " + w)
        Rp = Hx["repeat"]; src = "src6/handoff_extra.json:repeat (two executions of the same episodes: EST_v1 runs of 25 Nov and ANALYSIS_v1 section 6 runs; arms est:meas:5 and est:pewma:5:a0.7, loads 0/1/2, seeds 9800-9819)"; sc = Rp["seed_check"]
        P("RepeatEpisodesCompared", str(Rp["episodes_compared"]), src, "episodes compared"); P("RepeatEpisodeMaxDiff", f"{Rp['episode_max_abs_diff']:.2f}", src, "largest absolute TAA difference of one episode between the two executions (pp)"); P("RepeatEpisodeSdDiff", f"{Rp['episode_sd_diff']:.2f}", src, "SD of the per-episode TAA difference (pp)"); P("RepeatArmMeanMaxDiff", f"{Rp['arm_mean_max_abs_diff']:.2f}", src, "largest absolute difference of an arm mean over 20 seeds (pp)")
        P("RepeatSeedTaaA", f"{sc['frozen_series_sealed_runner_v5']:.2f}", src, "seed 9800, est:meas:5, load 1: value in the frozen ANALYSIS_v1 series (sealed runner aopt6_v5)"); P("RepeatSeedTaaB", f"{sc['re_execution_sealed_runner_v5']:.2f}", src, "the same episode re-executed with the same sealed runner on 27 Nov (not part of any series)"); P("RepeatSeedTaaOld", f"{sc['re_execution_earlier_runner_v3']:.2f}", src, "the same episode re-executed with the earlier sealed runner aopt6_v3"); P("RepeatSeedTaaEstVOne", f"{sc['est_v1_series_25_nov']:.2f}", src, "the same episode in the EST_v1 series of 25 Nov")
        Re = Hx["run_e"]; src = "src6/handoff_extra.json:run_e and src6/hwE_closure.json (hardware run E, closed as incomplete; nothing is inferred from it)"
        P("HwRunEPlannedEpisodes", str(Re["planned_episodes"]), src, "episodes planned"); P("HwRunECompletedEpisodes", str(Re["completed_episodes"]), src, "episodes completed"); P("HwRunECompletedEpisodesPerArm", "1", src, "completed episodes per arm (measured, benchmark, profile + EWMA: one each)"); P("HwRunEInterruptedEpisodes", str(Re["interrupted_episodes"]), src, "episodes interrupted"); P("HwRunEStopRule", "a board stopped answering; the addendum's failure rule ends the run and reports the pairs completed", src, "stop rule that fired"); P("HwRunERestorationVerified", "yes" if Re["restoration_verified_all_boards"] else "no", src, "tc, governor, background loads and power save verified on all three boards (RPi 4B on 2026-11-27 after a power cycle)")
    if Hh and Hh.get("fixed_margin"):
        for k, v in Hh["fixed_margin"].items():
            m, r, e = k.split("|"); nm = f"FixedMargin{MN[m]}{LN[r]}MeasuredMinus{KN[e]}"; src = "src6/select_heldout_cnn.json:fixed_margin (unrounded p)"; P(nm + "HolmPExact", f"{v['taa_p_holm']:.4f}" if v["taa_p_holm"] >= 0.0001 else "$<$0.0001", src, "Holm p, four decimals"); P(nm + "HolmShown", "yes" if v["taa_p_holm"] < 0.05 else "no", src, "Holm-adjusted p < 0.05, decided on the unrounded value"); P(nm + "Pairs", str(v["pairs"]), src, "paired seeds")
    if Bk:
        for k, v in Bk.items():
            if k.startswith("_"): continue
            nm = "Bk" + "".join(W[x] for x in k.split("|")); src = f"src6/backlog_summary.json:{k} (unrounded p)"; P(nm + "HolmPExact", f"{v['p_holm']:.4f}" if v["p_holm"] >= 0.0001 else "$<$0.0001", src, "Holm p, four decimals"); P(nm + "Pairs", str(v["pairs"]), src, "paired seeds")
    for wl, wn in (("cnn", "Cnn"), ("resnet", "Resnet")):
        Es = J(f"src6/est_summary_{wl}.json")
        if not Es: continue
        KE = dict(nom="Nominal", bench="Bench", prof="Profiled", meas="Measured", ewma="Ewma", pewma="ProfileEwma", pp90="ProfileQuantile"); LE = dict(L0="LoadZero", L1="LoadOne", L2="LoadTwo")
        for key, v in Es.items():
            f = key.split("|")
            if len(f) == 3 and f[0] in LE and "-" in f[1] and f[2] in ("fixed", "tuned") and isinstance(v, dict) and "n" in v:
                a_, b_ = f[1].split("-")
                if a_ in KE and b_ in KE:
                    nm = f"Est{wn}{LE[f[0]]}{KE[a_]}Minus{KE[b_]}{f[2].capitalize()}"; src = f"src6/est_summary_{wl}.json:{key}"; P(nm + "Pairs", str(v["n"]), src, "paired seeds")
                    if "holm_p" in v: P(nm + "HolmPExact", f"{v['holm_p']:.4f}" if v["holm_p"] >= 0.0001 else "$<$0.0001", src, "Holm p, four decimals")
    Ds = J("src6/dose_summary.json")
    if Ds:
        for wl, wn in (("cnn", "Cnn"), ("resnet", "Resnet")):
            v = Ds.get(f"{wl}|1.5")
            if v:
                for c, cn in (("measured-bench20", "MeasuredMinusBench"), ("measured-nominal", "MeasuredMinusNominal"), ("bench20-nominal", "BenchMinusNominal")): P(f"Dose{wn}OneHalf{cn}Pairs", str(v[c]["n"]), f"src6/dose_summary.json:{wl}|1.5", "paired seeds"); P(f"Dose{wn}OneHalf{cn}HolmPExact", f"{v[c]['holm_p']:.4f}" if v[c]["holm_p"] >= 0.0001 else "$<$0.0001", f"src6/dose_summary.json:{wl}|1.5", "Holm p, four decimals")
    Rm = J("src6/redraw_manifest.json")
    if Rm:
        src = "src6/redraw_manifest.json (completeness manifest written by data/export_manifests.py from the output directories; nothing rerun or repaired)"; h = Rm["heldout"]; fmt = lambda n: f"{n:,}".replace(",", "{,}")
        P("RedrawHeldoutRunsPlanned", fmt(h["planned"]), src, f"held-out redraw runs planned: {h['redraws']} redraws x {h['runs_per_redraw_expected']} runs"); P("RedrawHeldoutRunsDone", fmt(h["done"]), src, "held-out redraw runs completed"); P("RedrawHeldoutRunsMissing", str(len(h["missing"])), src, "held-out redraw runs missing"); P("RedrawHeldoutRunsPerRedraw", fmt(h["runs_per_redraw_expected"]), src, "runs per redraw"); P("RedrawHeldoutRedraws", str(h["redraws"]), src, "redraws besides the frozen draw")
        if len(h["missing"]) == 1: m = h["missing"][0]; P("RedrawMissingRedraw", str(m["redraw"]), src, "redraw index of the one missing run"); P("RedrawMissingSeed", str(m["seed"]), src, "seed of the one missing run"); P("RedrawMissingRegime", dict(skew="label-skew").get(m["regime"], m["regime"]), src, "regime of the one missing run"); P("RedrawMissingArm", "Oort" if m["arm"].startswith("oort") else m["arm"], src, f"arm of the one missing run ({m['arm']}); deterministic numerical error in the controller's sampling step, same error in every attempt; not repaired")
        P("RedrawSolverRunsPlanned", str(Rm["heldout_solver_layer"]["planned"]), src, "held-out redraw runs of the solver layer (second runner) planned"); P("RedrawSolverRunsDone", str(Rm["heldout_solver_layer"]["done"]), src, "of those, completed"); P("RedrawPassSixReplaysPlanned", str(Rm["pass6_replays"]["planned"]), src, "redraw replays of pass-6 device episodes planned (4 redraws)"); P("RedrawPassSixReplaysDone", str(Rm["pass6_replays"]["done"]), src, "of those, completed")
    Ta = J("src6/resnet_tier_audit.json")
    if Ta:
        src = "src6/resnet_tier_audit.json (audit by data/export_manifests.py of the EST_v1 held-out runs: ResNet-18, normal partition, seeds 10200-10219, loads 0/1/2; OBSERVATION, no causal claim)"; c = Ta["cells"]; KA = dict(measured="Measured", profiled="Profiled", profile_ewma="ProfileEwma"); LA = dict(L0="LoadZero", L1="LoadOne", L2="LoadTwo")
        P("TierAuditResnetVerified", "yes" if Ta["verified_zero_selections"] else "no", src, "measured, profiled and profile + EWMA at 50% margin: zero selections of RPi 4B and RPi 3B+ clients in every episode of every load level"); P("TierAuditResnetEpisodes", str(sum(v["episodes"] for v in c.values())), src, "episodes audited (3 estimators x 3 loads x 20 seeds)"); P("TierAuditResnetEpisodesPerCell", "20", src, "episodes per estimator and load level"); P("TierAuditResnetSelectionsSlowBoards", str(sum(v["selections_pi4"] + v["selections_pi3"] for v in c.values())), src, "selections (jobs assigned, on time or late) of RPi 4B or RPi 3B+ clients over all audited episodes"); P("TierAuditResnetClientsExcluded", str(c["measured|L1"]["clients_pi4_pi3"]), src, "clients on the RPi 4B and RPi 3B+ tiers"); P("TierAuditResnetClients", str(c["measured|L1"]["clients"]), src, "clients")
        for k, v in c.items():
            a_, l_ = k.split("|"); nm = f"TierAuditResnet{KA[a_]}{LA[l_]}"; P(nm + "NeverData", f"{v['data_on_never_selected_clients_pct_mean']:.0f}", src, f"share of all training samples on clients with zero selections in the episode (%), mean over 20 episodes: {a_}, {l_}"); P(nm + "NeverDataMin", f"{v['data_pct_min']:.0f}", src, "smallest value over the 20 seeds"); P(nm + "NeverDataMax", f"{v['data_pct_max']:.0f}", src, "largest value over the 20 seeds"); P(nm + "NeverClients", f"{v['clients_never_selected_pct_mean']:.0f}", src, "share of clients with zero selections (%)"); P(nm + "Selections", str(v["all_selections"]), src, "all selections in the 20 episodes (all on RPi 5 and the two server-host tiers)")
    open(f"{D}/new_macros_sel.md", "w").write("# Macros of the selection-rule study and hardware run D (generated by data/make_numbers.py)\n\n| macro | value | source | meaning |\n|---|---|---|---|\n" + "".join(f"| `\\res{n}` | {v} | {s} | {w} |\n" for n, v, s, w in NEW))
