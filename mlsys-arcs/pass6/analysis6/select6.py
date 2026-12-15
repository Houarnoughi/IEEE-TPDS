"""Selection rule (user decisions of 2026-11-26), applied to DEVELOPMENT runs only.
  Each arm family's setting = highest development TAA (mean over the development regimes: normal partition and speed-data correlation regime)
  subject to, in BOTH partitions separately:
     final accuracy  >= final accuracy of the measured estimator at 5% margin in that partition, minus 0.5 points (development means)
     class protection >= that of the measured estimator at 5% margin, minus a tolerance, where the metric is
           normal partition:      the mean accuracy of the 3 worst classes of the final model,
           correlated partition:  the accuracy on the two classes held mostly by the slowest tier,
       both as development means over seeds (not per seed), and the tolerance is max(2 points, 1 standard error of the paired difference
       against the baseline over the development runs).
  The speed-data correlation regime is a STRESS TEST (two classes moved almost entirely to the slowest device class), not a claim about real
  deployments, and the rule is PROTECTIVE BY DESIGN: it prefers settings that do not sacrifice the classes held by slow devices, at some cost
  in TAA. Development seeds: 10 for the CNN (600-609; four were added for this rule), 3 for ResNet-18 (501-503): the constrained choice for
  ResNet-18 has LOWER CONFIDENCE.
  The unconstrained choice (highest development TAA in the normal partition) is reported beside it.
  History: a first version of the rule used 'data held by clients selected at least once >= 95%' as coverage constraint. It was replaced by
  the worst-class constraint in both partitions after the speed-data correlation result (text_fixes item 34) showed that 'selected at least
  once' does not protect accuracy, and BEFORE any held-out run under SELECT_v1.
Families: deadline margin of each estimator (0-50%); speed filter (threshold 0.3-0.8 of the deadline) on the measured and benchmark estimators;
duration penalty (exponent 0.5-16); coverage floor (every N rounds, N = 2-40) and proportional participation quota (rho = 0.5, 0.75, 1 of the
data share) on the measured estimator at its unconstrained margin; quota on top of the duration penalty.
Usage: select6.py devcmds2 <cnn|resnet>  |  select6.py freeze <cnn|resnet>"""
import sys, os, json, hashlib, datetime, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); V = "aopt6_v5"; P = __import__("os").path.expanduser("~/") + "research/arcs-opt/.venv/bin/python"; P2 = __import__("os").path.expanduser("~/") + "mlsys-arcs/pass2/.venv/bin/python"; fn = lambda s: s.replace("+", "-").replace(":", "_").replace("@", "_at_").replace(",", "_")
cmd, wl = sys.argv[1], sys.argv[2]; ch = json.load(open(f"{H}/out/est_choice.json")); KINDS = ("nom", "bench", "prof", "meas", "ewma", "pewma", "pp90"); MARG = (0, 5, 10, 20, 30, 50); arm = lambda k, m: f"est:{k}:{m}" + (":" + ch[k]["options"] if k in ch else "")
NORM, SKEW, seeds = ((("ordinary_L0", "ordinary", "ordinary_L20"), ("ordinary_tierskew",), range(600, 610)) if wl == "cnn" else (("cifarp_ordinary",), ("cifarp_tierskew",), range(501, 504))); UM = json.load(open(f"{H}/manifests/EST_v1_{wl}.json"))["tuned_margin"]["meas"]; DPX = "4"
FAM = {f"margin_{k}": [arm(k, m) for m in MARG] for k in KINDS}
FAM.update(meas_sf=[f"est:meas:5:sf{t}" for t in ("0.3", "0.4", "0.5", "0.6", "0.7", "0.8")], bench_sf=[f"est:bench:5:sf{t}" for t in ("0.3", "0.4", "0.5", "0.6", "0.7", "0.8")], meas_dp=[f"est:meas:5:dp{x}" for x in ("0.5", "1", "2", "4", "8", "16")], bench_dp=[f"est:bench:5:dp{x}" for x in ("0.5", "1", "2", "4", "8", "16")],
           meas_cf=[f"est:meas:{UM}:cf{n}" for n in (2, 3, 5, 10, 20, 40)], meas_quota=[f"est:meas:{UM}:pq{r}" for r in ("0.5", "0.75", "1")], meas_dp_quota=[f"est:meas:5:dp{DPX}:pq{r}" for r in ("0.5", "0.75", "1")])
NEWARMS = [f"est:meas:{UM}:cf2", f"est:meas:{UM}:cf3"] + FAM["meas_quota"] + FAM["meas_dp_quota"]; ALL = list(dict.fromkeys(x for v in FAM.values() for x in v))
if cmd == "devcmds3":                              # four more CNN development seeds (606-609) for every arm in every development regime
    L = [f"env ARCS_RUNDIR=dev_v5 {P} {V}/run6.py arms dev {r} {{G}} 606 609 {a}" for r in NORM + SKEW for a in ALL]; open(f"{H}/logs/select_dev3_{wl}.cmds", "w").write("\n".join(L) + "\n"); print(len(L), "commands,", len(L) * 4, "episodes"); sys.exit()
if cmd == "devcmds2":                              # runs still missing after the first development stage (dev_v3): everything in the correlated regime, and the new arms in the normal partition
    L = [f"env ARCS_RUNDIR=dev_v5 {P} {V}/run6.py arms dev {r} {{G}} {seeds[0]} {seeds[-1]} {a}" for r in SKEW for a in ALL] + [f"env ARCS_RUNDIR=dev_v5 {P} {V}/run6.py arms dev {r} {{G}} {seeds[0]} {seeds[-1]} {a}" for r in NORM for a in NEWARMS]
    open(f"{H}/logs/select_dev2_{wl}.cmds", "w").write("\n".join(L) + "\n"); print(len(L), "commands,", len(L) * len(seeds), "episodes"); sys.exit()
def dev(a, regs):
    rows = []
    for r in regs:
        for s in seeds:
            f = next((x for x in (f"{H}/out/runs/dev_v5/{r}__{fn(a)}__s{s}.json", f"{H}/out/runs/dev_v3/{r}__{fn(a)}__s{s}.json") if os.path.exists(x)), None)
            if f is None: return None
            j = json.load(open(f)); x = np.array(j["n_part"]) + np.array(j["n_fail"]); n = np.array(j["n_samples"], float); ca = [c for c in j["class_acc"] if c is not None]; p3 = [k for k, t in enumerate(j["tiers"]) if t == "pi3"]
            rows.append((100 * j["auc"], 100 * j["final_acc"], 100 * float(np.mean(sorted(ca)[:3])), 100 * np.mean([j["class_acc"][k] for k in j["slow_classes"]]) if j.get("slow_classes") else np.nan, 100 * x[p3].sum() / max(x.sum(), 1), 100 * n[x == 0].sum() / n.sum(), 100 * min(ca)))
    R_ = np.array(rows); m = R_.mean(0); prot = R_[:, 3] if not np.isnan(m[3]) else R_[:, 2]          # class-protection metric per run: slow-tier classes (correlated regime) or mean of the 3 worst classes (normal partition)
    return dict(taa=float(m[0]), final=float(m[1]), worst3=float(m[2]), slow_class=None if np.isnan(m[3]) else float(m[3]), slow_tier_share=float(m[4]), data_never_selected=float(m[5]), worst_class=float(m[6]), protection=float(prot.mean()), _prot=[float(v) for v in prot], n_runs=len(rows))
bn, bs = dev("est:meas:5", NORM), dev("est:meas:5", SKEW); assert bn and bs, "baseline missing"; TAB = {}; SEL = {}
for fam, arms in FAM.items():
    TAB[fam] = {a: dict(normal=dev(a, NORM), skew=dev(a, SKEW)) for a in arms}; miss = [a for a, v in TAB[fam].items() if v["normal"] is None or v["skew"] is None]; assert not miss, (fam, miss)
    obj = lambda a: (len(NORM) * TAB[fam][a]["normal"]["taa"] + len(SKEW) * TAB[fam][a]["skew"]["taa"]) / (len(NORM) + len(SKEW))
    def passes(a):
        res = True
        for p_, b in (("normal", bn), ("skew", bs)):
            v = TAB[fam][a][p_]; d = np.array(v["_prot"]) - np.array(b["_prot"]); se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0; tol = max(2.0, se); v["protection_diff"] = float(d.mean()); v["protection_se"] = se; v["tolerance"] = tol; v["final_diff"] = v["final"] - b["final"]
            v["passes"] = bool(v["final_diff"] >= -0.5 and d.mean() >= -tol); res = res and v["passes"]
        return res
    ok = [a for a in arms if passes(a)]
    un = max(arms, key=lambda a: TAB[fam][a]["normal"]["taa"]); co = max(ok, key=obj) if ok else None
    SEL[fam] = dict(constrained=co, unconstrained=un, feasible=ok, objective={a: obj(a) for a in arms}, unconstrained_at_grid_edge=un in (arms[0], arms[-1]), constrained_at_grid_edge=(co in (arms[0], arms[-1])) if co else None)
    print(f"{wl} {fam:14s} " + " | ".join(f"{a.split(':', 2)[-1]}: {TAB[fam][a]['normal']['taa']:.1f}/{TAB[fam][a]['normal']['final_diff']:+.1f}/{TAB[fam][a]['normal']['protection_diff']:+.1f} ; {TAB[fam][a]['skew']['taa']:.1f}/{TAB[fam][a]['skew']['final_diff']:+.1f}/{TAB[fam][a]['skew']['protection_diff']:+.1f}" + ("*" if a in ok else "") for a in arms) + f"  -> constrained {co.split(':', 2)[-1] if co else 'NONE FEASIBLE'}; unconstrained {un.split(':', 2)[-1]}")
print(f"cells: normal TAA / final accuracy minus baseline / class protection minus baseline ; the same in the correlated regime ; * = satisfies the constraints. Baseline measured 5%: normal TAA {bn['taa']:.1f}, final {bn['final']:.1f}, 3 worst classes {bn['protection']:.1f} ; correlated TAA {bs['taa']:.1f}, final {bs['final']:.1f}, slow-tier classes {bs['protection']:.1f} ; runs per partition {bn['n_runs']} and {bs['n_runs']}")
CONF = "normal" if wl == "cnn" else "LOWER CONFIDENCE: three development seeds"
M = dict(id=f"SELECT_v1_{wl}", confidence_of_constrained_choice=CONF, frozen_at=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), post_hoc=True, rule=__doc__.split("Families:")[0].strip(), decided_by="user, 2026-11-26; the coverage constraint was replaced by the worst-class constraint in both partitions after the speed-data correlation result and before any held-out run under SELECT_v1",
         baseline=dict(normal=bn, skew=bs), development=dict(runner_new=open(f"{H}/{V}/VERSION").read().strip(), runner_first_stage=open(f"{H}/aopt6_v3/VERSION").read().strip(), normal_regimes=list(NORM), skew_regimes=list(SKEW), seeds=list(seeds), table=TAB), selected=SEL,
         note="Held-out runs made on 2026-11-25/26 BEFORE this rule (unconstrained margins EST_v1, speed filter and duration penalty EST_v2, coverage floors 5-40, SKEW_v1) are reported as 'unconstrained' results; they were not used to choose settings under this rule, but the speed-data correlation result motivated the change of constraint. Worst-class accuracy on six (CNN) or three (ResNet-18) development seeds is noisy; the 2-point tolerance is the user's choice.")
json.dump(M, open(f"{H}/manifests/SELECT_v1_{wl}.json", "w"), indent=1); s = hashlib.sha256(open(f"{H}/manifests/SELECT_v1_{wl}.json", "rb").read()).hexdigest(); open(f"{H}/manifests/SELECT_v1_{wl}.sha256", "w").write(s + f"  manifests/SELECT_v1_{wl}.json\n"); print("frozen", s)
hreg, hs = (((NORM + SKEW), (9800, 9810)) if wl == "cnn" else ((NORM + SKEW), (10200, 10210))); arms = ["est:meas:5", "est:nom:5"]
for fam, v in SEL.items(): arms += [a for a in (v["constrained"], v["unconstrained"]) if a]
L = [f"env ARCS_RUNDIR=heldout_v5 {P} {V}/run6.py arms heldout {r} {{G}} {lo} {lo + 9} {a}" for r in hreg for a in dict.fromkeys(arms) for lo in hs]; open(f"{H}/logs/select_heldout_{wl}.cmds", "w").write("\n".join(L) + "\n"); print(len(L), "held-out commands")
if wl == "cnn":                                    # other layers at the constrained (and the unconstrained) margin of the measured estimator
    cm = SEL["margin_meas"]["constrained"]; m = int(cm.split(":")[2]) if cm else 5; P4 = ["ordinary", "skew", "quality80", "skew_quality80", "noise30", "skew_noise30", "classdep40", "skew_classdep40", "featperm", "skew_featperm"]; MM = list(dict.fromkeys((m, UM)))
    L = [f"env ARCS_RUNDIR=heldout_v5 {P} {V}/run6.py arms heldout {r} {{G}} {lo} {lo + 9} M{mm}-{a}" for mm in MM for r in P4 for a in ("proxy", "oort:c0.95:b10", "rule:excl:2.0+div", "lcval+div", "fltrust") for lo in hs] + [f"env ARCS_RUNDIR=heldout_v5 {P} {V}/run6.py arms heldout ordinary {{G}} {lo} {lo + 9} M{mm}-cpsat:proxy" for mm in MM for lo in hs]
    L += [f"env ARCS_MARGIN={mm} ARCS_RUNDIR=heldoutA_v5 {P2} {V}/run6a.py cnn_ordinary {{G}} {lo} {lo + 9} {a}" for mm in MM for a in ("greedy_measured", "cpsat_1round", "tuned_bo", "tuned_nsga", "tuned_pso", "greedy_simple") for lo in (9200, 9210)] + [f"env ARCS_RUNDIR=heldoutA_v5 {P2} {V}/run6a.py cnn_ordinary {{G}} {lo} {lo + 9} {a}" for a in ("greedy_measured", "cpsat_1round", "tuned_bo", "tuned_nsga", "tuned_pso") for lo in (9200, 9210)]
    open(f"{H}/logs/select_layers_cnn.cmds", "w").write("\n".join(L) + "\n"); print(len(L), "other-layer commands at margins", MM)
