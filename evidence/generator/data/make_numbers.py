#!/usr/bin/env python3
"""Generates numbers.tex: every result value of the paper as a LaTeX macro (owner: the experiments session; do not edit numbers.tex by hand).
Run:  python3 -I data/make_numbers.py      Sources: data/src6/*.json (pass 6) and the frozen values of passes 1-5 listed in FROZEN below
(each with its source line in the frozen result files, as in NOTES.md).
Naming: \\res<Name> = mean (signed for contrasts), \\res<Name>Lo / \\res<Name>Hi = 95% interval bounds, \\res<Name>CI = "[lo, hi]".
Plain quantities (rates, times, counts) have a single macro. A machine-readable index is written to data/numbers_index.csv."""
import json, os, re, csv, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
D = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(D); S = lambda f: json.load(open(f"{D}/src6/{f}")) if os.path.exists(f"{D}/src6/{f}") else {}
S6, A, E, RUNS, NET, DIAG, RD, PI3 = S("summary6.json"), S("familyA.json"), S("summaryE.json"), S("runs6.json"), S("net_over_oort.json"), S("diag_skew.json"), S("redraw_summary.json"), S("pi3_memory_test.json")
OUT = []; seen = set()
def put(name, val, src, what):
    assert re.fullmatch(r"[A-Za-z]+", name), name; assert name not in seen, name; seen.add(name); OUT.append((name, str(val), src, what))
def sg(x, n=2): return f"{x:+.{n}f}".replace("-", "$-$").replace("+", "$+$")
def pl(x, n=2): return f"{x:.{n}f}".replace("-", "$-$")
def con(name, v, src, what, n=2):
    """contrast with interval: v has mean, lo, hi"""
    put(name, sg(v["mean"], n), src, what + " (mean, pp)")
    if v.get("lo") is not None: put(name + "Lo", pl(v["lo"], n), src, what + " (lower 95% bound)"); put(name + "Hi", pl(v["hi"], n), src, what + " (upper 95% bound)"); put(name + "CI", f"[{pl(v['lo'], n)},\\,{pl(v['hi'], n)}]", src, what + " (95% interval)")
W = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}
def nm(s):
    s = re.sub(r"n100k10", "HundredTen", s); s = re.sub(r"n100k20", "HundredTwenty", s); s = re.sub(r"n200k10", "TwoHundredTen", s); s = re.sub(r"n200k20", "TwoHundredTwenty", s)
    s = s.replace("quality80", "NoiseEighty").replace("noise30", "NoiseThirty").replace("classdep40", "ClassDep").replace("featperm", "PixelPerm").replace("fem_", "Fem ").replace("cifarp_", "Res ").replace("skew_", "Skew ").replace("duty_", "Coupled ").replace("cnn_ordinary", "Plain")
    s = s.replace("oort:c0.95:b10", "Oort").replace("rule:excl:2.0+div", "Rule").replace("rule:excl:2.0", "RuleNoCov").replace("lcval+div", "Learned").replace("fltrust", "Trust").replace("proxy@nominal", "Nominal").replace("proxy@bench", "Bench").replace("cpsat:proxy-proxy", "Cpsat").replace("cpsat:lcval-lcval", "CpsatLearned").replace("learned3", "PassThreeSignal").replace("proxy", "Naive")
    s = "".join(W.get(ch, ch) for ch in s); return "".join(p[:1].upper() + p[1:] for p in re.split(r"[^A-Za-z]+", s) if p)

# ---------------------------------------------------------------- frozen values of passes 1-5 (source: frozen result files; see NOTES.md section 1)
FROZEN = [("CostCnn", 2.74, 2.18, 3.30, "RESULTS_pass2.txt:11", "measured minus nominal costs, CNN, 24 clients, replay"), ("CostMlp", 2.32, 1.68, 2.96, "RESULTS_pass2.txt:27", "measured minus nominal, MLP"), ("CostFem", 1.94, 1.57, 2.32, "RESULTS_pass5.txt:109", "measured minus nominal, FEMNIST"),
  ("CostPhysPassFour", 2.55, 1.39, 3.70, "RESULTS_pass4.txt:162", "measured minus nominal, devices, pass 4"), ("CostPhysPassFive", 1.07, 0.07, 2.08, "RESULTS_pass5.txt:135", "measured minus nominal, devices, FEMNIST, pass 5"), ("CostPhysPassThree", 0.82, 0.10, 1.54, "RESULTS_pass3.txt:139", "measured minus nominal, devices, pass 3"),
  ("CpsatCnn", -0.14, -0.30, 0.02, "RESULTS_pass2.txt:12", "CP-SAT minus greedy, CNN"), ("CpsatMlp", -0.19, -0.33, -0.05, "RESULTS_pass2.txt:28", "CP-SAT minus greedy, MLP"), ("BoFinalist", -0.18, -0.21, -0.15, "RESULTS_pass3.txt:113", "BO finalist minus untuned anchor"), ("BoVsRandom", -0.03, -0.12, 0.06, "RESULTS_pass3.txt:128", "BO minus random search, held-out"),
  ("RuleGain", 5.28, 4.62, 5.94, "RESULTS_pass5.txt:16", "loss rule + coverage minus naive, ten regimes pooled"), ("TrustGain", 5.45, 4.80, 6.09, "RESULTS_pass5.txt:105", "FLTrust score minus naive, pooled"), ("LearnedGain", 6.11, 5.30, 6.93, "RESULTS_pass5.txt:16", "learned signal minus naive, pooled"),
  ("LearnedVsRule", 0.83, 0.25, 1.42, "RESULTS_pass5.txt:16", "learned minus loss rule, pooled"), ("LearnedVsTrust", 0.67, 0.28, 1.05, "RESULTS_pass5.txt:105", "learned minus FLTrust score, pooled"), ("LearnedVsRuleFem", -0.54, -1.04, -0.05, "RESULTS_pass5.txt:120", "learned minus loss rule, FEMNIST + 30% noise"),
  ("LearnedFemNatural", -1.40, -1.90, -0.90, "RESULTS_pass5.txt:111", "learned minus naive, FEMNIST writers"), ("LearnedRepeated", -0.04, -0.74, 0.67, "RESULTS_pass5.txt:12", "learned minus naive, repeated images"), ("LearnedNoiseEighty", 7.39, 6.16, 8.63, "RESULTS_pass5.txt:4", "learned minus naive, 80% label noise"),
  ("RandomVsNaiveNoiseEighty", 3.56, 2.48, 4.64, "RESULTS_pass4.txt:36", "random minus naive, 80% label noise"), ("TrustAggregation", -2.80, -3.19, -2.40, "RESULTS_pass5.txt:104", "FLTrust aggregation minus naive, pooled"), ("ClipFl", 1.01, 0.63, 1.39, "RESULTS_pass5.txt:106", "ClipFL-style pruning minus naive, pooled"),
  ("ValSetProvenance", -0.07, -0.25, 0.10, "RESULTS_pass5.txt:53", "clean validation set minus test-file set"), ("LearnedPhysPassFour", 10.08, 7.78, 12.38, "RESULTS_pass4.txt:117", "learned minus naive, devices, 80% noise, pass 4"), ("SkewPhysPassFour", -2.24, -3.84, -0.63, "RESULTS_pass4.txt:148", "pass-3 signal minus naive, skew, devices, pass 4"),
  ("LearnedVsRulePhysFem", -0.76, -2.22, 0.71, "RESULTS_pass5.txt:155", "learned minus rule, devices, FEMNIST, pass 5")]
# The values typed in FROZEN are NOT used for the macros: each macro is parsed from the cited line of the frozen result file (data/src/), and the typed
# triple only checks that the right number on the line was taken. A mismatch stops the script.
_PAT = re.compile(r"([+-]?\d+\.\d+)(?: pp)?(?: SD\s+[0-9.]+ 95% t)?\s*\[\s*([+-]?\d+\.\d+)\s*,\s*([+-]?\d+\.\d+)\s*\]")
for n, m, lo, hi, src, what in FROZEN:
    f, ln = src.split(":"); line = open(f"{D}/src/{f}", encoding="utf-8").read().split("\n")[int(ln) - 1]; cand = [tuple(float(x) for x in g) for g in _PAT.findall(line)]; cand += [(-a, -c, -b) for a, b, c in cand]
    hit = [c for c in cand if abs(c[0] - m) < 0.006 and abs(c[1] - lo) < 0.006 and abs(c[2] - hi) < 0.006]; assert hit, ("frozen value not found on its source line", n, src, line[:160])
    con(n, dict(mean=hit[0][0], lo=hit[0][1], hi=hit[0][2]), src, what)
for n, v, src, what in [("SkewReplayPassFour", "$-$0.15", "RESULTS_pass4.txt:149", "frozen single replay run of the pass-4 skew contrast"), ("ValSetWrongLabels", "0.41", "RESULTS_pass5.txt:59", "cost of 25% wrong server labels, pp"), ("LofoLow", "95", "RESULTS_pass5.txt:35", "leave-one-family-out retained share, low (%)"), ("LofoHigh", "99", "RESULTS_pass5.txt:37", "retained share, high (%)"), ("LofoRemap", "68", "RESULTS_pass5.txt:39", "retained share, label remap (%)"),
                         ("ReplayDeviceAgreeOld", "12 of 13", "data/fig5_phys_replay.csv", "replay-device agreement, passes 3-5, single replay run")]: put(n, v, src, what)

# ---------------------------------------------------------------- pass 6
for k, v in A.get("contrasts", {}).items():
    reg, arm = k.split("|"); con("HeldOut" + nm(arm.replace("cost", "CostContrast")) + nm(reg), v, f"familyA.json:contrasts.{k}", f"family A, {arm} minus greedy in {reg}" if arm != "cost" else f"measured minus nominal in {reg} (pass-6 rerun)")
for k, v in A.get("systems", {}).items():
    reg, arm = k.split("|")
    for f, lab, n in (("miss", "Miss", 1), ("round_med", "RoundMedian", 2), ("round_p95", "RoundPNinetyFive", 2), ("wasted_mb", "WastedMb", 2), ("sent_mb", "SentMb", 1), ("budget", "BudgetUse", 0), ("ttt", "TimeToSeventy", 0), ("dec_med", "DecisionMs", 1), ("dec_p95", "DecisionMsPNinetyFive", 1), ("taa", "Taa", 2)):
        if v.get(f) is not None: put("Sys" + lab + nm(arm) + nm(reg), pl(v[f], n), f"familyA.json:systems.{k}.{f}", f"systems metric {f}, {arm}, {reg}")
for k, v in S6.items():
    if k.startswith("sys|"):
        _, reg, arm = k.split("|")
        for f, lab, n in (("miss", "Miss", 1), ("round_med", "RoundMedian", 2), ("wasted_mb", "WastedMb", 2), ("budget", "BudgetUse", 0), ("ttt", "TimeToSeventy", 0), ("dec_med", "DecisionMs", 1), ("taa", "Taa", 2)):
            if v.get(f) is not None: put("Sys" + lab + nm(arm) + nm(reg), pl(v[f], n), f"summary6.json:{k}.{f}", f"systems metric {f}, {arm}, {reg}")
    elif k.startswith("head20|"): _, pz, reg = k.split("|"); con("Headroom" + nm(reg), v, f"summary6.json:{k}", f"hindsight headroom on 20 pairs, {reg}")
    elif k.startswith("share|"): _, pz, reg, a = k.split("|"); put("Share" + nm(a) + nm(reg), f"{100*v['share20']:.0f}", f"summary6.json:{k}", f"recovered share of the 20-pair headroom (%), {a}, {reg}"); put("ShareTenPairs" + nm(a) + nm(reg), f"{100*v['share10']:.0f}", f"summary6.json:{k}", f"share on the first 10 pairs (%), {a}, {reg}")
    elif k.startswith("B|pooled|"): con({"oort": "OortGain", "oort_defaults": "OortDefaultsGain", "lcval+div-oort": "LearnedOverOort", "loss rule-oort": "RuleOverOort", "FLTrust score-oort": "TrustOverOort"}[k[9:]], v, f"summary6.json:{k}", k[9:] + ", ten regimes pooled")
    elif k.startswith("B|ablation|"): con("OortWithout" + nm(k[11:].replace("no ", "").replace("none of the safeguards", "all").replace("/", " ")), v, f"summary6.json:{k}", "effect of removing: " + k[11:])
    elif k.startswith("B|"): con("OortGain" + nm(k[2:]), v, f"summary6.json:{k}", f"tuned Oort minus naive, {k[2:]}")
    elif k.startswith("F|"): con("RuleNoCovGain" + ("" if k == "F|pooled" else nm(k[2:])), v, f"summary6.json:{k}", f"loss rule without coverage minus naive, {k[2:]}")
    elif k.startswith("G|"): con("ScoringCharge" + nm(k[2:]), v, f"summary6.json:{k}", f"charged minus uncharged, {k[2:]}"); put("ChargedGain" + nm(k[2:]), sg(v["gain_charged"]), f"summary6.json:{k}", f"gain over naive with scoring time charged, {k[2:]}")
    elif k.startswith("C1|"): con("CostScale" + nm(k[3:].replace("_ordinary", "")), v, f"summary6.json:{k}", f"measured minus nominal, {k[3:]}")
    elif k.startswith("C|miss|"): r = nm(k[7:].replace("_ordinary", "")); put("MissMeasuredScale" + r, f"{100*v['measured']:.1f}", f"summary6.json:{k}", "miss rate with measured costs (%)"); put("MissNominalScale" + r, f"{100*v['nominal']:.1f}", f"summary6.json:{k}", "miss rate with nominal costs (%)")
    elif k.startswith("C2|decision|"): r = nm(k[12:].replace("_ordinary", "")); put("CpsatDecisionMsScale" + r, f"{v['cpsat_ms']:.0f}", f"summary6.json:{k}", "CP-SAT decision time (ms)"); put("GreedyDecisionMsScale" + r, f"{v['greedy_ms']:.1f}", f"summary6.json:{k}", "greedy decision time (ms)")
    elif k.startswith("C2|"): con("SearchScale" + nm(k[3:].replace("_ordinary", "").replace(" ", "")), v, f"summary6.json:{k}", f"CP-SAT minus greedy, {k[3:]}")
    elif k.startswith("C3|head|"): con("HeadroomScale" + nm(k[8:]), v, f"summary6.json:{k}", f"sampled-pool headroom, {k[8:]}")
    elif k.startswith("C3|"): _, reg, a = k.split("|"); con("SignalScale" + nm(a) + nm(reg), v, f"summary6.json:{k}", f"{a} minus naive, {reg}")
    elif k == "D|cost": con("CostResnet", v, "summary6.json:D|cost", "measured minus nominal, ResNet-18"); [put(n_, f"{100*v[f]:.1f}", "summary6.json:D|cost", w) for n_, f, w in (("MissMeasuredResnet", "miss_measured", "miss rate measured (%)"), ("MissNominalResnet", "miss_nominal", "miss rate nominal (%)"), ("WastedMeasuredResnet", "wasted_measured", "wasted bytes measured (%)"), ("WastedNominalResnet", "wasted_nominal", "wasted bytes nominal (%)"))]
    elif k.startswith("D|search|"): con("SearchResnet" + nm(k[9:]), v, f"summary6.json:{k}", f"CP-SAT minus greedy, ResNet-18, {k[9:]} signal")
    elif k.startswith("D|head|"): con("HeadroomResnet" + nm(k[7:].replace("cifarp_", "")), v, f"summary6.json:{k}", f"sampled-pool headroom, {k[7:]}")
    elif k.startswith("D|cifarp"): _, reg, a = k.split("|"); con("SignalResnet" + nm(a) + nm(reg.replace("cifarp_", "")), v, f"summary6.json:{k}", f"{a} minus naive, {reg}")
    elif k.startswith("D|bench") or k.startswith("BENCH|"): con("Bench" + nm(k.split("|", 1)[1]), v, f"summary6.json:{k}", "benchmark-scaled baseline: " + k)
for k, v in NET.items(): con("NetOverOort" + nm(k.split("@")[0]) + ("Charged" if "@charge" in k else "Uncharged"), v, f"net_over_oort.json:{k}", f"{k} minus tuned Oort, ten regimes pooled")
for k, v in E.items():
    if "|level|" in k or k.endswith("|ratios") or k.endswith("|host") or k.endswith("|apply_ms") or k.startswith("AB|"): continue
    exp, c = k.split("|"); con("Phys" + nm(exp.replace("ctl_", "Controlled ").replace("cont_", "Contended ").replace("nopi4_", "NoPiFour ").replace("np3_", "NoPiThree ").replace("cifar_", "Resnet ").replace("ond_", "Ondemand ")) + nm(c.replace("-", " Minus ")), dict(mean=v["phys"], lo=v["lo"], hi=v["hi"]), f"summaryE.json:{k}", f"devices, {exp}: {c}")
    if v.get("replay") is not None: put("Replay" + nm(exp.replace("ctl_", "Controlled ").replace("cont_", "Contended ").replace("nopi4_", "NoPiFour ").replace("np3_", "NoPiThree ").replace("cifar_", "Resnet ").replace("ond_", "Ondemand ")) + nm(c.replace("-", " Minus ")), sg(v["replay"]), f"summaryE.json:{k}", f"replay of the same episodes, {exp}: {c}")
for k, v in E.items():
    if k.startswith("AB|") and k.endswith("|contrast"): con("Delta" + nm(k.split("|")[1]), dict(mean=v["diff"], lo=v["lo"], hi=v["hi"]), f"summaryE.json:{k}", "paired difference of the cost contrast: " + k.split("|")[1])
if DIAG:
    d = DIAG["learned3-proxy"]; put("SkewRedrawMin", sg(d["rep_min"]), "diag_skew.json", "pass-4 skew contrast, lowest of 8 replay redraws"); put("SkewRedrawMax", sg(d["rep_max"]), "diag_skew.json", "highest of 8 redraws"); put("SkewRedrawMean", sg(d["rep_mean"]), "diag_skew.json", "mean of 8 redraws"); put("SkewRedrawSd", pl(d["rep_sd"]), "diag_skew.json", "SD across redraws of the 16-episode mean")
for k, v in RD.items():
    if isinstance(v, dict) and "mean" in v: con("Redraw" + nm(k), v, f"redraw_summary.json:{k}", "mini-batch redraw study: " + k); [put("Redraw" + nm(k) + lab, pl(v[f]) if isinstance(v[f], float) else str(v[f]), f"redraw_summary.json:{k}", f"redraw study {f}: {k}") for f, lab in (("sd_redraw", "Sd"), ("wide_lo", "WideLo"), ("wide_hi", "WideHi")) if v.get(f) is not None]
    elif not isinstance(v, dict): put("Redraw" + nm(k), str(v), f"redraw_summary.json:{k}", "redraw study: " + k)
for f in sorted(os.listdir(f"{D}/src6")):
    if f.startswith("bench_scoring_"): b = json.load(open(f"{D}/src6/{f}")); tag = nm(f[14:-5].replace("cuda0", "Gpu").replace("cpu", "Cpu").replace("resnet18p", "Resnet").replace("cnn", "Cnn").replace("_", " ")); put("ScoringMsLearned" + tag, f"{b['learned_scoring_ms'][0]:.0f}", f, "learned-signal scoring time per round (ms)"); put("ScoringMsTrust" + tag, f"{b['fltrust_score_ms'][0]:.0f}", f, "FLTrust-score time per round (ms)")
    if f.startswith("feas_cifarp_ordinary"):
        t = json.load(open(f"{D}/src6/{f}"))["tiers"]
        for d_, lab in (("pi3", "PiThree"), ("pi4", "PiFour"), ("pi5", "PiFive")): put("FeasibleResnetIntFour" + lab, f"{100*t[d_]['INT4']:.0f}", f, f"slots available and on time with INT4, ResNet-18, {d_} (%)"); put("FeasibleResnetFp" + lab, f"{100*t[d_]['FP32']:.1f}", f, f"same with FP32, {d_} (%)")
if PI3:
    ok = [s for s in PI3["samples"] if "used" in s]; put("PiThreeResnetRssMb", f"{max(s['rss_mb'] for s in ok):.0f}", "pi3_memory_test.json", "peak resident memory of one ResNet-18 client on the Pi 3B+ (MiB)"); put("PiThreeRamMb", "904", "free -m", "usable RAM of the Pi 3B+ (MiB)"); put("PiThreeMinAvailableMb", f"{min(s['avail'] for s in ok)}", "pi3_memory_test.json", "lowest available memory during the job (MiB)"); put("PiThreeSwapMb", f"{max(s['swap_used'] for s in ok)}", "pi3_memory_test.json", "peak swap in use (MiB)"); put("PiThreeMaxTemp", f"{max(s['temp'] for s in ok):.0f}", "pi3_memory_test.json", "peak temperature (deg C)")
import make_numbers_new as NEWM
_bad2 = NEWM.run(put); print("section-11 values that differ from the data:", len(_bad2))
import make_numbers_rev as REVM
REVM.run(put)
import make_numbers_rev2 as REVM2
REVM2.run(put)
import make_numbers_sel as SELM
SELM.run(put)
import make_numbers_lit as LIT
_bad = LIT.run(put); print("typed literals that disagree with the data:", len(_bad), "(see data/numbers_disagreements.md)")
DEPRECATED = {"MechCorrSlowClassVsOnTime": "DEPRECATED 2026-11-27: the set of arms entering this across-arm summary was not fixed in advance (it grew from 22 to 25 as stages finished); drop the coefficient and use the named 5%-versus-50% margin contrast (\\resMechMarginFiftyMinusFive*)", "MechCorrOtherClassVsOnTime": "DEPRECATED 2026-11-27: the set of arms entering this across-arm summary was not fixed in advance (it grew from 22 to 25 as stages finished); drop the coefficient and use the named 5%-versus-50% margin contrast (\\resMechMarginFiftyMinusFive*)", "MechSlowClassSlope": "DEPRECATED 2026-11-27: the set of arms entering this across-arm summary was not fixed in advance (it grew from 22 to 25 as stages finished); drop the coefficient and use the named 5%-versus-50% margin contrast (\\resMechMarginFiftyMinusFive*)", "MechArms": "DEPRECATED 2026-11-27: the set of arms entering this across-arm summary was not fixed in advance (it grew from 22 to 25 as stages finished); drop the coefficient and use the named 5%-versus-50% margin contrast (\\resMechMarginFiftyMinusFive*)", "MechSlowClassMin": "DEPRECATED 2026-11-27: the set of arms entering this across-arm summary was not fixed in advance (it grew from 22 to 25 as stages finished); drop the coefficient and use the named 5%-versus-50% margin contrast (\\resMechMarginFiftyMinusFive*)", "MechSlowClassMax": "DEPRECATED 2026-11-27: the set of arms entering this across-arm summary was not fixed in advance (it grew from 22 to 25 as stages finished); drop the coefficient and use the named 5%-versus-50% margin contrast (\\resMechMarginFiftyMinusFive*)", "MechOtherClassMin": "DEPRECATED 2026-11-27: the set of arms entering this across-arm summary was not fixed in advance (it grew from 22 to 25 as stages finished); drop the coefficient and use the named 5%-versus-50% margin contrast (\\resMechMarginFiftyMinusFive*)", "MechOtherClassMax": "DEPRECATED 2026-11-27: the set of arms entering this across-arm summary was not fixed in advance (it grew from 22 to 25 as stages finished); drop the coefficient and use the named 5%-versus-50% margin contrast (\\resMechMarginFiftyMinusFive*)", "PhysResnetCostNaiveMinusNominal": "use \\resPhysResnetCost (all 4 pairs); this macro held +4.33 (2 pairs) until 2026-11-25 and now equals \\resPhysResnetCost", "PhysResnetCostNaiveMinusNominalLo": "use \\resPhysResnetCostLo", "PhysResnetCostNaiveMinusNominalHi": "use \\resPhysResnetCostHi", "PhysResnetCostNaiveMinusNominalCI": "use \\resPhysResnetCostCI", "EpisodesPassSixFirstRun": "129 = count before the completion run; the text should use \\resEpisodesPassSixDone"}
open(f"{R}/numbers.tex", "w").write("% numbers.tex -- GENERATED by data/make_numbers.py; do not edit by hand. Every result value of the paper; sources in data/numbers_index.csv.\n" + "".join((f"% DEPRECATED (kept so that old text still compiles): {DEPRECATED[n]}\n" if n in DEPRECATED else "") + f"\\newcommand{{\\res{n}}}{{{v}}}\n" for n, v, _, _ in OUT))
open(f"{D}/numbers_disagreements.md", "a").write("\n## Values proposed in WRITING_NOTES.md section 11 that differ from the data\n\n| macro | proposed | from the data | source | meaning |\n|---|---|---|---|---|\n" + "".join(f"| `\\res{n}` | {t} | {a_} | {s_} | {w} |\n" for n, t, a_, s_, w in _bad2) + ("\nNone.\n" if not _bad2 else ""))
with open(f"{D}/numbers_index.csv", "w", newline="") as fh: w = csv.writer(fh); w.writerow(["macro", "value", "source", "meaning"]); [w.writerow(["\\res" + n, v, s, m]) for n, v, s, m in OUT]
print("numbers.tex:", len(OUT), "macros")
