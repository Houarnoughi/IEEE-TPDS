"""Macros requested in WRITING_NOTES.md section 11 (called by make_numbers.py). Every value is computed from data files; the value proposed in
section 11 is used ONLY to check agreement. Disagreements go to data/numbers_disagreements.md (appended by make_numbers.py)."""
import json, os, re, csv, glob, statistics as st
D = os.path.dirname(os.path.abspath(__file__)); HOME = __import__("release_inputs").inputs_root(); BAD = []; NEW = []
J = lambda f: json.load(open(f"{D}/{f}"))
def run(put):
    def P(name, val, src, what, proposed=None, tol=1e-9):
        put(name, val, src, what); NEW.append((name, str(val), proposed, src, what))
        if proposed is not None:
            a = str(val).replace("$-$", "-").replace("$+$", "+").replace("$", "").replace("{,}", "")
            try: ok = abs(float(a) - float(proposed)) <= tol
            except ValueError: ok = a == proposed
            if not ok: BAD.append((name, proposed, a, src, what))
    f2 = lambda x, n=2: f"{x:.{n}f}"; sg = lambda x, n=2: f"{x:+.{n}f}".replace("-", "$-$").replace("+", "$+$"); neg = lambda x, n=2: f"{x:.{n}f}".replace("-", "$-$"); th = lambda n: f"{n:,}".replace(",", "{,}")
    def CI(name, m, lo, hi, src, what, pm=None, plo=None, phi=None, signed=True, n=2):
        P(name, sg(m, n) if signed else f2(m, n), src, what + " (mean)", pm, 0.005); P(name + "Lo", neg(lo, n), src, what + " (lower 95% bound)", plo, 0.005); P(name + "Hi", neg(hi, n), src, what + " (upper 95% bound)", phi, 0.005); P(name + "CI", f"[{neg(lo, n)},\\,{neg(hi, n)}]", src, what + " (95% interval)")
    # ---- 1. profile actually used (INT4 check)
    def count(pat):
        c = {"FP32": 0, "INT8": 0, "INT4": 0}
        for f in glob.glob(pat):
            j = json.load(open(f))          # attempted jobs, from the per-round log (the stored profile_counts hold successful uploads only)
            for L in j["log"]:
                for i, p in L["selected"]: c[p] += 1
        return c
    sets = [("pass4/out/phys/physical_cost_proxy_ep[0-9]*.json", "pass-4 device episodes, measured costs"), ("pass4/out/phys/physical_cost_proxy_nominal_ep[0-9]*.json", "pass-4 device episodes, nominal costs"), ("pass4/out/phys/replay_signal_q80_lcval-div_ep[0-9]*.json", "pass-4 replay of the learned-signal episodes"), ("pass5/out/phys/physical_fem_cost_proxy_ep[0-9]*.json", "pass-5 FEMNIST device episodes, measured costs")]
    tot = {"FP32": 0, "INT8": 0, "INT4": 0}
    for pat, _ in sets:
        c = count(f"{HOME}/{pat}")
        for k in tot: tot[k] += c[k]
    P("ProfileJobsSmall", th(sum(tot.values())), "profile counts of: " + "; ".join(x for _, x in sets), "small-model jobs checked for their upload profile", "8436"); P("ProfileJobsSmallNotIntFour", str(tot["FP32"] + tot["INT8"]), "same files", "of these, jobs with INT8 or FP32")
    allc = {"FP32": 0, "INT8": 0, "INT4": 0}; ne = 0
    for pat in ("pass4/out/phys/physical_*_ep[0-9]*.json", "pass5/out/phys/physical_*_ep[0-9]*.json", "pass6/out/phys/physical_ctl_*_ep[0-9]*.json", "pass6/out/phys/physical_cont_*_ep[0-9]*.json", "pass6/out/phys/physical_nopi4_*_ep[0-9]*.json"):
        fs = [f for f in glob.glob(f"{HOME}/{pat}") if not re.search(r"_r\d+\.json$", f)]; ne += len(fs)
        for f in fs:
            c = count(f)
            for k in allc: allc[k] += c[k]
    P("ProfileJobsDevicesSmall", th(sum(allc.values())), "all preregistered small-model device episodes of passes 4-6 (%d episodes; every arm is a greedy arm)" % ne, "jobs in all small-model device episodes of passes 4-6"); P("ProfileJobsDevicesSmallNotIntFour", str(allc["FP32"] + allc["INT8"]), "same", "of these, jobs with INT8 or FP32")
    dm = J("src6/diag_heldout_miss.json")["rows"]; rc = count(f"{HOME}/pass6/out/phys/physical_cifar_cost_*_ep[0-9].json"); nr = len(dm) + sum(rc.values())
    P("ProfileJobsResnet", th(nr), "src6/diag_heldout_miss.json (%d jobs, 2 held-out pairs, both arms) + the 8 physical ResNet-18 episodes (%d jobs)" % (len(dm), sum(rc.values())), "ResNet-18 jobs checked for their upload profile", "940"); P("ProfileJobsResnetNotIntFour", str(sum(1 for r in dm if r["profile"] != "INT4") + rc["FP32"] + rc["INT8"]), "same", "of these, jobs with INT8 or FP32")
    PC = J("src6/profile_checks.json"); v = PC["cnn|INT4-FP32|round_avg"]; CI("ProfileRoundCostCnn", -v["mean"], -v["hi"], -v["lo"], "src6/profile_checks.json:cnn|INT4-FP32|round_avg (sign flipped)", "accuracy lost by INT4 against FP32 at equal rounds, CNN, pp", "0.50", "0.20", "0.80", signed=False)
    P("ProfileRoundsIntFour", f"{PC['cnn|INT4']['rounds']:.0f}", "src6/profile_checks.json:cnn|INT4.rounds", "rounds completed in the time budget with INT4, CNN (rounded)", "28"); P("ProfileRoundsIntFourExact", f2(PC["cnn|INT4"]["rounds"], 1), "same", "same, one decimal", "28.4"); P("ProfileRoundsFp", f"{PC['cnn|FP32']['rounds']:.0f}", "src6/profile_checks.json:cnn|FP32.rounds", "rounds with FP32, CNN (rounded)", "15"); P("ProfileRoundsFpExact", f2(PC["cnn|FP32"]["rounds"], 1), "same", "same, one decimal", "15.4"); P("ProfileRoundsIntEight", f2(PC["cnn|INT8"]["rounds"], 1), "same", "rounds with INT8, CNN")
    v = PC["cnn|INT4-FP32|taa"]; CI("ProfileTaaCnn", v["mean"], v["lo"], v["hi"], "src6/profile_checks.json:cnn|INT4-FP32|taa", "TAA of INT4 minus FP32 under the time budget, CNN, pp", "6.53", "5.36", "7.71")
    v = PC["cnn|INT4-INT8|taa"]; CI("ProfileTaaCnnVsIntEight", v["mean"], v["lo"], v["hi"], "src6/profile_checks.json:cnn|INT4-INT8|taa", "TAA of INT4 minus INT8, CNN, pp"); v = PC["cnn|INT4-INT8|round_avg"]; CI("ProfileRoundCostCnnVsIntEight", -v["mean"], -v["hi"], -v["lo"], "src6/profile_checks.json:cnn|INT4-INT8|round_avg (sign flipped)", "accuracy lost by INT4 against INT8 at equal rounds, CNN, pp", signed=False)
    v = PC["resnet|INT4-FP32|round_avg"]; CI("ProfileRoundCostResnet", -v["mean"], -v["hi"], -v["lo"], "src6/profile_checks.json:resnet|INT4-FP32|round_avg (sign flipped)", "accuracy lost by INT4 against FP32 at equal rounds, ResNet-18, pp (4 seeds: not resolved)", signed=False); v = PC["resnet|INT4-FP32|taa"]; CI("ProfileTaaResnet", v["mean"], v["lo"], v["hi"], "src6/profile_checks.json:resnet|INT4-FP32|taa", "TAA of INT4 minus FP32, ResNet-18, pp")
    P("ProfileSeedsCnn", str(PC["cnn|INT4-FP32|taa"]["n"]), "src6/profile_checks.json", "development seeds of the forced-profile check, CNN"); P("ProfileSeedsResnet", str(PC["resnet|INT4-FP32|taa"]["n"]), "src6/profile_checks.json", "development seeds, ResNet-18", "4")
    ng = lambda reg: [PC[f"ng|{reg}|{a}"]["share_int8"] + PC[f"ng|{reg}|{a}"]["share_fp32"] for a in ("cpsat_1round", "planner_H6", "oracle_planner_H6")]
    P("ProfileLargerShareMin", f"{min(ng('cnn_ordinary')):.0f}", "src6/profile_checks.json:ng|cnn_ordinary|{cpsat_1round,planner_H6,oracle_planner_H6}", "smallest share of jobs with a larger profile among CP-SAT and the planners, no coupling (%)", "12"); P("ProfileLargerShareMax", f"{max(ng('cnn_ordinary')):.0f}", "same", "largest share, no coupling (%)", "15"); P("ProfileLargerShareCoupledMin", f"{min(ng('duty_A')):.0f}", "src6/profile_checks.json:ng|duty_A|*", "smallest share, coupled regime A (%); the text says 'over 70%'"); P("ProfileLargerShareCoupledMax", f"{max(ng('duty_A')):.0f}", "same", "largest share, coupled regime A (%)")
    P("ProfileLargerSharePpo", f"{PC['ng|cnn_ordinary|ppo_long']['share_int8'] + PC['ng|cnn_ordinary|ppo_long']['share_fp32'] + PC['ng|duty_A|ppo_long']['share_int8'] + PC['ng|duty_A|ppo_long']['share_fp32']:.0f}", "src6/profile_checks.json:ng|*|ppo_long", "share of PPO jobs with a larger profile (%)")
    # ---- 2. replay-versus-device agreement (criterion: same sign and replay mean inside the device interval)
    E = J("src6/summaryE.json"); F5 = list(csv.DictReader(open(f"{D}/fig5_phys_replay.csv"))); old = [r for r in F5 if "(P6)" not in r["label"]]; ag_old = sum(1 for r in old if (float(r["rep"]) > 0) == (float(r["phys"]) > 0) and float(r["phys_lo"]) <= float(r["rep"]) <= float(r["phys_hi"]))
    p6 = ["ctl_cost|proxy-proxy@nominal", "cont_cost|proxy-proxy@nominal", "nopi4_cost|proxy-proxy@nominal", "ctl_signal|lcval+div-proxy", "ctl_signal|rule:excl:2.0+div-proxy", "ctl_signal|lcval+div-rule:excl:2.0+div", "ctl_skew|learned3-proxy", "cifar_cost|proxy-proxy@nominal"]; ag6 = sum(1 for k in p6 if (E[k]["replay"] > 0) == (E[k]["phys"] > 0) and E[k]["lo"] <= E[k]["replay"] <= E[k]["hi"])
    P("ReplayDeviceAgreeCount", str(ag_old + ag6), "fig5_phys_replay.csv (passes 3-5, %d contrasts) + src6/summaryE.json (pass 6, %d preregistered contrasts)" % (len(old), len(p6)), "contrasts where replay agrees with the devices", "19"); P("ReplayDeviceTotal", str(len(old) + len(p6)), "same", "preregistered device contrasts completed", "21"); P("ReplayDeviceAgree", f"{ag_old + ag6} of {len(old) + len(p6)}", "same", "agreement count as text", "19 of 21"); P("ReplayDeviceDrawnTotal", str(len(old) + len(p6) - 1), "same", "contrasts drawn in the agreement figure (the ResNet-18 contrast is not drawn)", "20"); P("ReplayDeviceAgreePassSix", f"{ag6} of {len(p6)}", "src6/summaryE.json", "pass-6 agreement"); P("ReplayDeviceAgreeOldRecount", f"{ag_old} of {len(old)}", "fig5_phys_replay.csv", "passes 3-5 agreement, recomputed", "12 of 13")
    # ---- 3. ResNet-18 on the devices (4 of 4 pairs)
    c = E["cifar_cost|proxy-proxy@nominal"]; CI("PhysResnetCost", c["phys"], c["lo"], c["hi"], "src6/summaryE.json:cifar_cost|proxy-proxy@nominal", "measured minus nominal costs, ResNet-18, devices, pp", "-0.17", "-10.97", "10.63"); P("PhysResnetPairs", str(c["n"]), "same", "completed ResNet-18 device pairs", "4"); P("ReplayPhysResnetCost", sg(c["replay"]), "same", "replay of the same four episodes, pp", "+0.07", 0.005)
    M6 = J("src6/PHYSICAL_v1.json"); devs = M6["setups"]["ctl_cifar"]["devices"]; tabr = json.load(open(f"{HOME}/pass6/out/cost_table6.json"))["resnet18p"]; rows = []
    for kind in ("physical", "replay"):
        for arm, nm in (("proxy_at_nominal", "Nominal"), ("proxy", "Measured")):
            att = late = 0; pd = {d: [0, 0] for d in devs}
            for ep in range(4):
                j = json.load(open(f"{HOME}/pass6/out/phys/{kind}_cifar_cost_{arm}_ep{ep}.json"))
                for L in j["log"]:
                    Fl = {tuple(x) for x in L["failed"]}; sel = {devs[i % 5]: i for i, p in L["selected"]}; nb = sum(d in sel for d in ("pi5", "pi4", "pi3"))
                    for i, p in L["selected"]:
                        d = devs[i % 5]; att += 1; late += (i, p) in Fl; pd[d][0] += 1; pd[d][1] += (i, p) in Fl
                        if kind == "physical" and (L.get("completions") or {}).get(str(i)) is not None: rows.append((d, ep, nb, L["completions"][str(i)], L["predicted"][str(i)]))
            pre = "PhysResnet" if kind == "physical" else "ReplayPhysResnet"; P(pre + "Miss" + nm, f2(100 * late / att, 1), f"pass6/out/phys/{kind}_cifar_cost_{arm}_ep0-3.json ({late} of {att} uploads)", f"deadline miss rate, ResNet-18, {kind}, {nm.lower()} costs (%)", {"PhysResnetMissNominal": "5.9", "PhysResnetMissMeasured": "4.1"}.get(pre + "Miss" + nm), 0.05)
            if kind == "physical": P(pre + "PiThreeLate" + nm, str(pd["pi3"][1]), "same", f"late Pi 3B+ jobs, {nm.lower()} costs"); P(pre + "PiThreeJobs" + nm, str(pd["pi3"][0]), "same", f"Pi 3B+ jobs, {nm.lower()} costs")
    # ---- 4. cost-table prediction error and shared-medium contention
    rr = [E[f"{e}|ratios"][d]["ratio"] for e in ("ctl_cost", "ctl_signal", "ctl_skew") for d in ("pi5", "pi4", "pi3")]; P("CostTableErrSmallPct", f"{100 * max(abs(x - 1) for x in rr):.0f}", "src6/summaryE.json:{ctl_cost,ctl_signal,ctl_skew}|ratios (boards; range %.2f-%.2f)" % (min(rr), max(rr)), "largest deviation of observed/predicted completion on the boards, small model, controlled devices (%)", "4", 0.5)
    for d, nm, pr in (("pi5", "PiFive", "1.16"), ("pi4", "PiFour", "1.08"), ("pi3", "PiThree", None)):
        q = [x for x in rows if x[0] == d]; P("PhysResnetRatio" + nm, f2(st.mean(x[3] / x[4] for x in q)), f"8 physical ResNet-18 episodes, {len(q)} completed jobs on {d}: mean of observed/predicted", f"observed over predicted completion, ResNet-18, {d}" + (" (on-time jobs only)" if d == "pi3" else ""), pr, 0.005); P("PhysResnetRatioOfMeans" + nm, f2(st.mean(x[3] for x in q) / st.mean(x[4] for x in q)), "same: ratio of the means", f"ratio of mean observed to mean predicted completion, {d}")
        if d != "pi3":
            for nb, lab, pp in ((2, "Two", "2.0" if d == "pi5" else None), (3, "Three", "5.0" if d == "pi5" else None)):
                z = [x[3] - x[4] for x in q if x[2] == nb]; P(f"ContentionExcess{lab}Boards" + nm, sg(st.mean(z), 1), f"same episodes, {len(z)} jobs in rounds where {nb} boards received the model", f"observed minus predicted completion on {d} when {nb} boards receive the model (s)", pp, 0.05)
    lo_, hi_ = min(st.mean(x[3] / x[4] for x in rows if x[0] == d) for d in ("pi5", "pi4")), max(st.mean(x[3] / x[4] for x in rows if x[0] == d) for d in ("pi5", "pi4")); P("PhysResnetUnderestimateMinPct", f"{100 * (lo_ - 1):.0f}", "same", "smallest underestimate of completion among Pi 5 and Pi 4B, ResNet-18 (%)", "8", 0.5); P("PhysResnetUnderestimateMaxPct", f"{100 * (hi_ - 1):.0f}", "same", "largest (%)", "16", 0.5)
    V = J("src6/concurrency_cost_variant.json"); P("ContentionTermSeconds", f2(V["seconds_per_extra_board"]), "src6/concurrency_cost_variant.json", "post hoc download term: seconds per additional board receiving the model (fitted on episodes 0-1)"); P("ContentionTermSecondsRounded", f"{V['seconds_per_extra_board']:.0f}", "same", "same, rounded", "2")
    for d, nm, b, a in (("pi5", "PiFive", "1.18", "1.05"), ("pi4", "PiFour", "1.09", "1.03")): t = V["devices"][f"{d}|test episodes 2-3"]; P("ContentionBiasBefore" + nm, f2(t["ratio_before"]), "src6/concurrency_cost_variant.json (test episodes 2-3)", f"observed/predicted on {d} before the download term", b, 0.005); P("ContentionBiasAfter" + nm, f2(t["ratio_after"]), "same", f"after the download term", a, 0.005)
    G = J("src6/pi5_error_diag.json"); P("ContentionRestAlone", f2(G["pi5_alone"]["rest"], 1), "src6/pi5_error_diag.json", "non-training time of a Pi 5 job alone (s)", "7.9", 0.05); P("ContentionRestTogether", f2(G["pi5_with_two_other_boards"]["rest"], 1), "same", "with two other boards receiving the model (s)", "13.7", 0.05); P("ContentionTrainAlone", f2(G["pi5_alone"]["train"], 1), "same", "Pi 5 training time alone (s)", "8.0", 0.05); P("ContentionTrainTogether", f2(G["pi5_with_two_other_boards"]["train"], 1), "same", "with the others (s)", "7.9", 0.05)
    # ---- 5. pass-6 episode counts
    MP = M6["experiments"]; planned = 0; done = 0
    for e, X in MP.items():
        if e.startswith("smoke"): continue
        n = len(X["episode_seeds"]) * len(X["arms"]); planned += n; done += len([f for f in glob.glob(f"{HOME}/pass6/out/phys/physical_{e}_*_ep[0-9]*.json") if not re.search(r"_r\d+\.json$", f)])
    comp = J("src6/PHYSICAL_v1_completion.json"); nrer = len(comp["episodes_to_run"])
    P("EpisodesPassSixPlanned", str(planned), "src6/PHYSICAL_v1.json (experiments x seeds x arms)", "preregistered physical episodes of pass 6", "132"); P("EpisodesPassSixDone", str(done), "pass6/out/phys/physical_*", "completed preregistered physical episodes of pass 6 (after the completion run of 2026-11-25)"); P("EpisodesPassSixFirstRun", str(done - nrer), "same minus the completion run", "completed in the first run (before the RPi 3B+ incident stopped the queue)", "129"); P("EpisodesPassSixCompletionRun", str(nrer), "src6/PHYSICAL_v1_completion.json", "episodes run on 2026-11-25 under the completion addendum (one of them replaces the incident episode)")
    P("EpisodesPassSixLost", "1", "pass6/logs/phys.log (episode cifar_cost proxy@nominal 2, first attempt: no record survived)", "incident episode: started, lost with the RPi 3B+, not counted, rerun under the addendum")
    old = 0; per = {}
    for ps in (3, 4, 5):
        mf = json.load(open(f"{HOME}/pass{ps}/manifests/PHYSICAL_v1.json")); n = 0
        for e, X in mf["experiments"].items(): n += len([f for f in glob.glob(f"{HOME}/pass{ps}/out/phys/physical_{e}_*_ep[0-9]*.json")])
        per[ps] = n; old += n
    P("EpisodesPassesThreeToFive", str(old), "pass3-5/out/phys/physical_* for the experiments of each PHYSICAL_v1.json (%s)" % ", ".join(f"pass {k}: {v}" for k, v in per.items()), "completed preregistered physical FL episodes, passes 3-5", "200"); P("EpisodesTotalDone", str(old + done), "sum", "completed preregistered physical FL episodes, passes 3-6 (without the deadline-tight check)")
    open(f"{D}/new_macros_section11.md", "w").write("# Macros added for WRITING_NOTES.md section 11 (generated by data/make_numbers.py)\n\n| macro | value from the data | value proposed in section 11 | source | meaning |\n|---|---|---|---|---|\n" + "".join(f"| `\\res{n}` | {v} | {p if p is not None else ''} | {s} | {w} |\n" for n, v, p, s, w in NEW))
    return BAD
