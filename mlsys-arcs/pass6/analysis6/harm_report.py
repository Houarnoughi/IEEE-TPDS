"""Secondary endpoints of manifests/ANALYSIS_v1_addendum_harm.md: (a) harm reduction, (b) quota dose-response with trend test, (c) three-level wording;
plus the precision calculation for the slow-tier metric. Usage: harm_report.py <cnn|resnet>"""
import sys, os, json, glob, numpy as np
from scipy.stats import t as Td
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{H}/aopt6_v5"); from lib6 import ci
wl = sys.argv[1]; fn = lambda s: s.replace("+", "-").replace(":", "_").replace("@", "_at_"); S = json.load(open(f"{H}/manifests/SELECT_v1_{wl}.json")); BASE = "est:meas:5"
NORM, SKEW, seeds = ((("ordinary_L0", "ordinary", "ordinary_L20"), ("ordinary_tierskew",), range(9800, 9820)) if wl == "cnn" else (("cifarp_ordinary",), ("cifarp_tierskew",), range(10200, 10220))); PARTS = dict(normal=NORM, correlated=SKEW)
def one(a, r, s):
    f = next((x for x in (f"{H}/out/runs/heldout_v5/{r}__{fn(a)}__s{s}.json", f"{H}/out/runs/heldout_v5b/{r}__{fn(a)}__s{s}.json") if os.path.exists(x)), None)
    if f is None: return None
    j = json.load(open(f)); ca = sorted(c for c in j["class_acc"] if c is not None); prot = 100 * np.mean([j["class_acc"][k] for k in j["slow_classes"]]) if j.get("slow_classes") else 100 * np.mean(ca[:3]); return np.array([100 * j["auc"], 100 * j["final_acc"], prot])
def arr(a, regs):                                  # seeds x (taa, final, protection metric); None if a seed is missing
    out = []
    for s in seeds:
        v = [one(a, r, s) for r in regs]
        if any(x is None for x in v): return None
        out.append(np.mean(v, 0))
    return np.array(out)
def C(d): m, lo, hi, sd, n, p = ci(d); return dict(mean=float(m), lo=float(lo), hi=float(hi), sd=float(sd), p=float(p), pairs=int(n))
def level(c): return ("protection shown" + (" (small loss shown)" if c["hi"] < 0 else "")) if c["lo"] >= -2.0 else ("harm shown" if c["hi"] < 0 else "inconclusive (interval)")
MET = ("taa", "final", "protection"); OUT = dict(addendum=open(f"{H}/manifests/ANALYSIS_v1_addendum_harm.sha256").read().split()[0], label="SECONDARY", protection_metric=dict(normal="mean of the 3 worst classes", correlated="slow-tier classes"), harm_reduction={}, curve={}, trend={}, three_level={}, missing=[])
B = {p: arr(BASE, r) for p, r in PARTS.items()}
if wl == "cnn": PAIRS = [("margin50", "est:meas:50", "est:meas:50:pq", ("0.25", "0.5", "1")), ("penalty4", "est:meas:5:dp4", "est:meas:5:dp4:pq", ("0.25", "0.5", "1"))]
else: PAIRS = [("margin50", "est:meas:50", "est:meas:50:pq", ("0.5",)), ("penalty4", "est:meas:5:dp4", "est:meas:5:dp4:pq", ("1",))]
rng = np.random.default_rng(1)
for bn, base, pre, strengths in PAIRS:
    for pn, regs in PARTS.items():
        A0 = arr(base, regs)
        if A0 is None: OUT["missing"].append(f"{base}|{pn}"); continue
        c0 = {m: C(A0[:, i] - B[pn][:, i]) for i, m in enumerate(MET)}; OUT["curve"][f"{bn}|0|{pn}"] = dict(vs_baseline=c0, label="strength 0 = base"); pts = {0.0: A0}
        for r in strengths:
            A = arr(pre + r, regs)
            if A is None: OUT["missing"].append(f"{pre}{r}|{pn}"); continue
            pts[float(r)] = A; vb = {m: C(A[:, i] - B[pn][:, i]) for i, m in enumerate(MET)}; v0 = {m: C(A[:, i] - A0[:, i]) for i, m in enumerate(MET)}
            status = "exploratory" if (wl == "cnn" and r == "0.5") else "confirmatory"; OUT["curve"][f"{bn}|{r}|{pn}"] = dict(vs_baseline=vb, vs_base=v0, status=status)
            h = dict(v0, status=status, wording="reduces the harm" if v0["protection"]["lo"] > 0 else "harm reduction not shown", base_loss=c0["protection"], quota_loss=vb["protection"])
            if c0["protection"]["hi"] < 0:
                q, b = A[:, 2] - B[pn][:, 2], A0[:, 2] - B[pn][:, 2]; idx = rng.integers(0, len(q), (10000, len(q))); bs = 1 - q[idx].mean(1) / b[idx].mean(1); h["share_of_loss_removed"] = dict(mean=float(1 - q.mean() / b.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
            OUT["harm_reduction"][f"{bn}|{r}|{pn}"] = h
            print(f"(a) {wl} {bn:9s} quota {r:4s} {pn:10s} [{status}] quota-base: protection {v0['protection']['mean']:+.1f} [{v0['protection']['lo']:+.1f}, {v0['protection']['hi']:+.1f}] TAA {v0['taa']['mean']:+.2f} [{v0['taa']['lo']:+.2f}, {v0['taa']['hi']:+.2f}] final {v0['final']['mean']:+.1f} | vs measured-5%: protection {vb['protection']['mean']:+.1f} [{vb['protection']['lo']:+.1f}, {vb['protection']['hi']:+.1f}] TAA {vb['taa']['mean']:+.2f} [{vb['taa']['lo']:+.2f}, {vb['taa']['hi']:+.2f}] -> {h['wording']}; {level(vb['protection'])}" + (f"; loss removed {100 * h['share_of_loss_removed']['mean']:.0f}% [{100 * h['share_of_loss_removed']['lo']:.0f}, {100 * h['share_of_loss_removed']['hi']:.0f}]" if "share_of_loss_removed" in h else ""))
        print(f"    {wl} {bn:9s} quota 0    {pn:10s} base vs measured-5%: protection {c0['protection']['mean']:+.1f} [{c0['protection']['lo']:+.1f}, {c0['protection']['hi']:+.1f}] TAA {c0['taa']['mean']:+.2f} [{c0['taa']['lo']:+.2f}, {c0['taa']['hi']:+.2f}] -> {level(c0['protection'])}")
        if len(pts) == 4:
            x = np.array(sorted(pts)); 
            for i, m in enumerate(MET):
                sl = np.array([np.polyfit(x, [pts[k][s_, i] for k in x], 1)[0] for s_ in range(len(seeds))]); c = C(sl); c["shown"] = bool(c["lo"] > 0 or c["hi"] < 0); OUT["trend"][f"{bn}|{pn}|{m}"] = c
            print(f"(b) {wl} {bn:9s} {pn:10s} slope per unit of strength: " + " | ".join(f"{m} {OUT['trend'][f'{bn}|{pn}|{m}']['mean']:+.2f} [{OUT['trend'][f'{bn}|{pn}|{m}']['lo']:+.2f}, {OUT['trend'][f'{bn}|{pn}|{m}']['hi']:+.2f}]" for m in MET))
ARMS = list(dict.fromkeys([a for v in S["selected"].values() for a in (v["constrained"], v["unconstrained"]) if a and a != BASE] + [pre + r for _, _, pre, st in PAIRS for r in st] + [b for _, b, _, _ in PAIRS]))
for a in ARMS:
    for pn, regs in PARTS.items():
        A = arr(a, regs)
        if A is None: continue
        c = C(A[:, 2] - B[pn][:, 2]); OUT["three_level"][f"{a}|{pn}"] = dict(c, wording=level(c))
print("(c) three-level wording:", json.dumps({k: v["wording"] for k, v in OUT["three_level"].items()})[:3000])
if wl == "cnn":                                    # precision of the slow-tier metric, correlated partition
    fs = sorted(glob.glob(f"{H}/out/runs/heldout_v5/ordinary_tierskew__*.json"), key=os.path.getmtime); tm = [os.path.getmtime(f) for f in glob.glob(f"{H}/out/runs/heldout_v5/ordinary*__s98*.json")]; per = (max(tm) - min(tm)) / len(tm); PR = {}
    for r in ("0.5", "1"):
        for bn, base, pre, _ in PAIRS:
            k = f"{bn}|{r}|correlated"
            if k not in OUT["curve"]: continue
            sd = OUT["curve"][k]["vs_baseline"]["protection"]["sd"]; n = 2
            while Td.ppf(0.975, n - 1) * sd / np.sqrt(n) > 2.0: n += 1
            PR[k] = dict(sd=sd, half_width_now=float(Td.ppf(0.975, 19) * sd / np.sqrt(20)), seeds_for_half_width_2=n, episodes=2 * n, machine_hours_at_observed_rate=2 * n * per / 3600.0, point_estimate=OUT["curve"][k]["vs_baseline"]["protection"]["mean"], taa=OUT["curve"][k]["vs_baseline"]["taa"]["mean"])
    OUT["precision"] = dict(values=PR, seconds_per_cnn_episode_wall=per, note="wall time per episode observed on 26 Nov with three replay processes on half of the machine while other stages ran; one arm plus the baseline on the correlated regime"); print("precision:", json.dumps(PR))
    OUT["qualifies_for_confirmation"] = [k for k, v in OUT["curve"].items() if k.endswith("|correlated") and "vs_base" in v and v["vs_baseline"]["protection"]["mean"] >= -2.0 and v["vs_baseline"]["taa"]["mean"] > 0]; print("qualifies (point estimate >= -2 and TAA gain > 0):", OUT["qualifies_for_confirmation"])
json.dump(OUT, open(f"{H}/out/harm_summary_{wl}.json", "w"), indent=1); print("missing:", OUT["missing"])
