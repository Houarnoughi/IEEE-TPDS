"""POST HOC variance study (pass 6): how much do the main replay contrasts move when the clients' local mini-batches are redrawn?
Draw 0 = the frozen run; draws 1-4 = redraws (same partition, model initialisation, traces, schedules; other mini-batch seed).
For each contrast: per-draw mean and paired 95% t interval; the mean over draws (per pair/episode average, then t interval);
SD across draws of the contrast mean; 'wide' interval = envelope of the per-draw intervals (lowest lower bound, highest upper bound).
Replay-versus-device agreement (paper criterion: same sign, and the replay mean lies inside the device interval) is recounted with the frozen draw,
with every draw, and with the mean over draws. Writes out/redraw_summary.json and prints a text table."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib6 import *
R = [0, 1, 2, 3, 4]; OUT = {}
def stat(per_draw, key, label):
    """per_draw: {draw: array of paired differences (pp)}; only complete draws are used"""
    n0 = len(per_draw.get(0, [])); ok = [r for r in R if r in per_draw and len(per_draw[r]) == n0 and n0 > 1]
    if 0 not in ok or len(ok) < 2: print(f"   {label:58s} incomplete: draws {[(r, len(per_draw.get(r, []))) for r in R]}"); return None
    C = {r: ci(per_draw[r]) for r in ok}; means = [C[r][0] for r in ok]; avg = np.mean([per_draw[r] for r in ok], 0); m, lo, hi, sd, n, p = ci(avg)
    o = dict(mean=float(m), lo=float(lo), hi=float(hi), n=int(n), draws=len(ok), frozen=float(C[0][0]), frozen_lo=float(C[0][1]), frozen_hi=float(C[0][2]), draw_means=[float(x) for x in means], sd_redraw=float(np.std(means, ddof=1)),
             wide_lo=float(min(C[r][1] for r in ok)), wide_hi=float(max(C[r][2] for r in ok)), min_draw=float(min(means)), max_draw=float(max(means)), positive_draws=int(sum(C[r][1] > 0 for r in ok)), negative_draws=int(sum(C[r][2] < 0 for r in ok)), helps_draws=int(sum(C[r][0] >= 1.0 and C[r][1] > 0 for r in ok)))
    OUT[key] = o; print(f"   {label:58s} frozen {C[0][0]:+6.2f} [{C[0][1]:+6.2f},{C[0][2]:+6.2f}] | draws " + " ".join(f"{x:+6.2f}" for x in means) + f" | SD {o['sd_redraw']:.2f} | mean of {len(ok)} {m:+6.2f} [{lo:+6.2f},{hi:+6.2f}] | wide [{o['wide_lo']:+6.2f},{o['wide_hi']:+6.2f}] | helps in {o['helps_draws']}/{len(ok)} draws"); return o
def runs(split, reg, arm, seeds, r):
    d = f"{H}/out/runs/{split}" + (f"_redraw{r}" if r else ""); out = {}
    for s in seeds:
        f = f"{d}/{reg}__{fn(arm)}__s{s}.json"; f5 = os.path.expanduser(f"~/mlsys-arcs/pass5/out/runs/heldout/{reg}__{fn(arm)}__s{s}.json")
        if r == 0 and split == "heldout" and os.path.exists(f5): f = f5          # draw 0 = the frozen run (pass 5 where the arm was frozen there, as in the report)
        if os.path.exists(f): out[s] = json.load(open(f))["auc"]
    return out
def hd(split, regs, a, b, seeds):
    """pooled over regimes: per pair, mean over regimes of a - b"""
    pd = {}
    for r in R:
        X = [(runs(split, g, a, seeds, r), runs(split, g, b, seeds, r)) for g in regs]
        if all(len(x) == len(seeds) and len(y) == len(seeds) for x, y in X): pd[r] = np.mean([[100 * (x[s] - y[s]) for s in seeds] for x, y in X], 0)
    return pd
P4 = ["ordinary", "skew", "quality80", "skew_quality80", "noise30", "skew_noise30", "classdep40", "skew_classdep40", "featperm", "skew_featperm"]; S5 = range(9800, 9820); OO = "oort:c0.95:b10"
print("=== A. held-out replay contrasts (20 pairs), mini-batch redraws")
stat(hd("heldoutA", ["cnn_ordinary"], "greedy_measured", "greedy_simple", range(9200, 9220)), "cost_cnn", "measured - nominal costs, CNN, 24 clients")
stat(hd("heldout", ["n200k20_ordinary"], "proxy", "proxy@nominal", range(10000, 10020)), "cost_n200k20", "measured - nominal costs, 200 clients, K=20")
stat(hd("heldout", ["cifarp_ordinary"], "proxy", "proxy@nominal", range(10200, 10220)), "cost_resnet", "measured - nominal costs, ResNet-18")
for key, a, b, lab in (("oort_minus_naive", OO, "proxy", "tuned Oort - naive, ten regimes pooled"), ("learned_minus_oort", "lcval+div", OO, "learned - tuned Oort, pooled"), ("rule_minus_oort", "rule:excl:2.0+div", OO, "loss rule - tuned Oort, pooled"), ("trust_minus_oort", "fltrust", OO, "FLTrust score - tuned Oort, pooled"),
                       ("learned_minus_naive", "lcval+div", "proxy", "learned - naive, pooled"), ("rule_minus_naive", "rule:excl:2.0+div", "proxy", "loss rule - naive, pooled"), ("learned_minus_rule", "lcval+div", "rule:excl:2.0+div", "learned - loss rule, pooled")): stat(hd("heldout", P4, a, b, S5), key, lab)
for g in ("quality80", "noise30", "skew", "ordinary"): stat(hd("heldout", [g], "lcval+div", OO, S5), f"learned_minus_oort_{g}", f"learned - tuned Oort, {g}"); stat(hd("heldout", [g], OO, "proxy", S5), f"oort_minus_naive_{g}", f"tuned Oort - naive, {g}")

print("=== B. replay-versus-device contrasts: frozen replay draw, four redraws, and recount of the agreement")
PH = [(3, "cost", "greedy_measured", "greedy_nominal", 6, "Costs: FMNIST (P3)"), (3, "signal", "greedy_learned", "greedy_measured", 4, "Learned: noise 80pct (P3)"), (4, "cost", "proxy", "proxy_nominal", 12, "Costs: FMNIST (P4)"), (4, "signal_q80", "lcval+div", "proxy", 12, "Learned: noise 80pct (P4)"),
      (4, "signal_q80", "learned3", "proxy", 12, "P3 signal: noise 80pct (P4)"), (4, "signal_n30", "lcval+div", "proxy", 12, "Learned: noise 30pct (P4)"), (4, "skew", "lcval+div", "proxy", 16, "Learned: skew (P4)"), (4, "skew", "learned3", "proxy", 16, "P3 signal: skew (P4)"),
      (5, "fem_cost", "proxy", "proxy@nominal", 8, "Costs: FEMNIST (P5)"), (5, "fem_signal", "lcval+div", "proxy", 8, "Learned: FEMNIST (P5)"), (5, "fem_signal", "m:fem+div", "proxy", 8, "FEMNIST-fitted (P5)"), (5, "fem_signal", "rule:excl:2.0+div", "proxy", 8, "Loss rule: FEMNIST (P5)"), (5, "fem_signal", "lcval+div", "rule:excl:2.0+div", 8, "Learned - rule: FEMNIST (P5)"),
      (6, "ctl_cost", "proxy", "proxy@nominal", 12, "Costs: controlled (P6)"), (6, "cont_cost", "proxy", "proxy@nominal", 8, "Costs: contended (P6)"), (6, "nopi4_cost", "proxy", "proxy@nominal", 8, "Costs: no Pi 4 (P6)"), (6, "ctl_signal", "lcval+div", "proxy", 12, "Learned: noise 80pct (P6)"),
      (6, "ctl_signal", "rule:excl:2.0+div", "proxy", 12, "Loss rule: noise 80pct (P6)"), (6, "ctl_signal", "lcval+div", "rule:excl:2.0+div", 12, "Learned - rule (P6)"), (6, "ctl_skew", "learned3", "proxy", 16, "P3 signal: skew (P6)")]
f4 = lambda a: a.replace("+", "-").replace(":", "_").replace("@", "_at_")
def pfile(ps, kind, exp, arm, ep, r):
    if ps == 6: return f"{H}/out/phys/{kind}_{exp}_{f4(arm)}_ep{ep}" + (f"_r{r}" if r else "") + ".json"
    if r: return f"{H}/out/redraw_phys/p{ps}_{exp}_{f4(arm)}_ep{ep}_r{r}.json"
    return os.path.expanduser(f"~/mlsys-arcs/pass{ps}/out/phys/{kind}_{exp}_{f4(arm)}_ep{ep}.json")
def pd_(ps, kind, exp, a, b, n, r):
    d = []
    for ep in range(n):
        fa, fb = pfile(ps, kind, exp, a, ep, r), pfile(ps, kind, exp, b, ep, r)
        if os.path.exists(fa) and os.path.exists(fb): d.append(100 * (json.load(open(fa))["auc"] - json.load(open(fb))["auc"]))
    return np.array(d)
agree = lambda rep, P: bool(np.sign(rep) == np.sign(P[0]) and P[1] <= rep <= P[2])
T = {"old": dict(frozen=[0, 0], mean=[0, 0], inwide=[0, 0], alldraws=[0, 0]), "p6": dict(frozen=[0, 0], mean=[0, 0], inwide=[0, 0], alldraws=[0, 0])}; rows = []
for ps, exp, a, b, n, lab in PH:
    P = ci(pd_(ps, "physical", exp, a, b, n, 0)); o = stat({r: pd_(ps, "replay", exp, a, b, n, r) for r in R}, "phys_" + lab, lab)
    if o is None: continue
    ag0 = agree(o["frozen"], P); agm = agree(o["mean"], P); agd = [agree(x, P) for x in o["draw_means"]]; inw = bool(o["wide_lo"] <= P[0] <= o["wide_hi"]); o.update(phys=float(P[0]), phys_lo=float(P[1]), phys_hi=float(P[2]), agree_frozen=ag0, agree_mean=agm, agree_draws=int(sum(agd)), phys_in_wide=inw, label=lab, pass_=ps)
    g = T["p6" if ps == 6 else "old"]
    for k, v in (("frozen", ag0), ("mean", agm), ("inwide", inw), ("alldraws", all(agd))): g[k][0] += int(v); g[k][1] += 1
    print(f"      devices {P[0]:+6.2f} [{P[1]:+6.2f},{P[2]:+6.2f}] n{P[4]} | agree: frozen {ag0}, mean of draws {agm}, draws agreeing {sum(agd)}/{len(agd)} | device mean inside wide replay interval: {inw}")
for g, lab in (("old", "passes 3-5 (13 contrasts)"), ("p6", "pass 6 (7 completed contrasts)")):
    t = T[g]; print(f"   AGREEMENT {lab}: frozen single draw {t['frozen'][0]}/{t['frozen'][1]} | mean of draws {t['mean'][0]}/{t['mean'][1]} | every draw agrees {t['alldraws'][0]}/{t['alldraws'][1]} | device mean inside wide replay interval {t['inwide'][0]}/{t['inwide'][1]}")
    for k in t: OUT[f"agree_{g}_{k}"] = f"{t[k][0]} of {t[k][1]}"
sds = [o["sd_redraw"] for k, o in OUT.items() if isinstance(o, dict) and k.startswith("phys_")]; sdh = [o["sd_redraw"] for k, o in OUT.items() if isinstance(o, dict) and not k.startswith("phys_")]
if sds: OUT["sd_phys_median"] = f"{np.median(sds):.2f}"; OUT["sd_phys_max"] = f"{np.max(sds):.2f}"; print(f"   SD across redraws of a replay contrast over 4-16 device episodes: median {np.median(sds):.2f}, max {np.max(sds):.2f} pp")
if sdh: OUT["sd_heldout_median"] = f"{np.median(sdh):.2f}"; OUT["sd_heldout_max"] = f"{np.max(sdh):.2f}"; print(f"   SD across redraws of a held-out contrast over 20 pairs: median {np.median(sdh):.2f}, max {np.max(sdh):.2f} pp")
json.dump(OUT, open(f"{H}/out/redraw_summary.json", "w"), indent=1)
