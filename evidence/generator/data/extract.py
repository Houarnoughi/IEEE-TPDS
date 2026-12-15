#!/usr/bin/env python3
"""Build every plot CSV in ./data from the copied result files in ./data/src.

No number is typed here: each value is parsed from a result file, and each CSV
row records the file and line it came from (column `src`).
Run:  python3 -I data/extract.py   (from the paper directory)
"""
import csv, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
NUM = r"([+\-]?\d+(?:\.\d+)?)"


def lines(name):
    with open(os.path.join(SRC, name), encoding="utf-8") as f:
        return f.read().replace("−", "-").splitlines()


def fnum(s):
    return float(s.replace("−", "-").replace("+", ""))


def ci_after(name, key, section=None, nth=0, after_key=True):
    """Find the line containing `key` (inside `section`, if given) and return
    (mean, lo, hi, src) for the first 'mean ... [lo, hi]' after the key."""
    L = lines(name)
    start = 0
    if section is not None:
        start = next(i for i, l in enumerate(L) if section in l)
    hits = [i for i in range(start, len(L)) if key in L[i]]
    i = hits[nth]
    rest = L[i].split(key, 1)[1] if after_key else L[i]
    m = re.search(NUM + r"\s*(?:pp|MB|x0\.01)?\s*(?:SD\s*[\d.]+\s*)?(?:95% t\s*)?\[\s*" + NUM + r",\s*" + NUM + r"\]", rest)
    if not m:
        raise ValueError(f"no interval after {key!r} in {name}:{i+1}: {L[i]}")
    return fnum(m.group(1)), fnum(m.group(2)), fnum(m.group(3)), f"{name}:{i+1}"


def ci_line(name, pattern, key):
    """Like ci_after, but the line must match the regex `pattern`."""
    L = lines(name)
    i = next(i for i, l in enumerate(L) if re.search(pattern, l))
    rest = L[i].split(key, 1)[1]
    m = re.search(NUM + r"\s*(?:pp)?\s*\[\s*" + NUM + r",\s*" + NUM + r"\]", rest)
    return fnum(m.group(1)), fnum(m.group(2)), fnum(m.group(3)), f"{name}:{i+1}"


def report_ci(name, key, col):
    """Report tables written as 'x pp (lo to hi)'. Return the `col`-th such
    triple on the first line containing `key`."""
    L = lines(name)
    i = next(i for i, l in enumerate(L) if key in l)
    trip = re.findall(NUM + r"\s*pp\s*\(\s*" + NUM + r"\s*to\s*" + NUM + r"\s*\)", L[i])
    a, b, c = trip[col]
    return fnum(a), fnum(b), fnum(c), f"{name}:{i+1}"


def write(name, header, rows):
    for r in rows:
        for x in r:
            assert not (isinstance(x, str) and ("," in x or re.search(r"(?<!\\)%", x))), (name, x)
    with open(os.path.join(HERE, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([f"{x:.4g}" if isinstance(x, float) else x for x in r])
    print(f"wrote {name}: {len(rows)} rows")


# ---------------------------------------------------------------- Fig. 1
def fig1():
    R2, R3, R4, R5 = "RESULTS_pass2.txt", "RESULTS_pass3.txt", "RESULTS_pass4.txt", "RESULTS_pass5.txt"
    rows = []
    # panel a: resource layer (ordinary regime, no client defects)
    a = [
        ("Measured costs (replay)", ci_after(R2, "1 profiling: greedy_measured - greedy_simple (AUC)", "cnn_ordinary"), "held-out"),
        ("Measured costs (physical)", ci_after(R4, "physical proxy - proxy_nominal: AUC", "experiment cost"), "physical"),
        ("Measured costs (FEMNIST)", ci_after(R5, "cost: proxy measured - nominal estimates (fem_natural)"), "held-out"),
        ("Exact one-round search", ci_after(R2, "2 search: cpsat_1round - greedy_measured (AUC)", "cnn_ordinary"), "held-out"),
        ("Planner with true future", report_ci("arcsopt_pass2_report_2026-11-23.md", "| A | 55 %", 1), "development"),
        ("RL with PPO", ci_after("dev_eval.txt", "ppo_long - greedy_default (warm start):"), "development"),
        ("Offline tuning (BO)", ci_after(R3, "qlognehvi: noise-aware F1 held-out AUC - anchor"), "held-out"),
    ]
    fam_a = ["cost", "cost", "cost", "opt", "opt", "opt", "opt"]
    for k, (lab, (m, lo, hi, s), split) in enumerate(a):
        rows.append(["a", k, lab + (" (dev.)" if split == "development" else ""), fam_a[k], m, lo, hi, split, s])
    # panel b: client-quality layer, 80% label noise on one third of clients.
    # Reference = loss-seeking utility (the proxy). Random and headroom: pass-4 pairs.
    m, lo, hi, s = ci_after(R4, "proxy - random_feasible", "--- quality80")
    rows.append(["b", 0, "Random selection", "rand", -m, -hi, -lo, "held-out", s + " (sign flipped)"])
    for k, (lab, key) in enumerate([("Loss rule", "rule-proxy"), ("FLTrust score", None), ("Learned signal", "lcval+div-proxy")], start=1):
        if key is None:
            m, lo, hi, s = ci_after(R5, "prior-proxy", "FLTrust score as selection quality80 ")
        else:
            m, lo, hi, s = ci_after(R5, key, "  quality80 ")
        rows.append(["b", k, lab, "learn" if lab.startswith("Learned") else "check", m, lo, hi, "held-out", s])
    m, lo, hi, s = ci_after(R4, "headroom oracle - proxy", "--- quality80")
    rows.append(["b", 9, "Hindsight headroom", "head", m, lo, hi, "held-out", s])
    fid = {"cost": 1, "opt": 2, "rand": 3, "check": 4, "learn": 5, "head": 6}
    rows = [r[:4] + [fid[r[3]]] + r[4:] for r in rows]
    hdr = ["panel", "order", "label", "family", "fid", "mean", "lo", "hi", "split", "src"]
    write("fig1a_resource.csv", hdr, [r for r in rows if r[0] == "a"])
    write("fig1b_quality.csv", hdr, [r for r in rows if r[0] == "b"])


# ---------------------------------------------------------------- Fig. 4
def fig4():
    d = json.load(open(os.path.join(SRC, "deadline_validation2.json")))
    rows = []
    for k, c in enumerate(d["per_config"]):
        rows.append([c["endpoint"], {"pi5": 1, "pi3": 2}[c["endpoint"]], c["model"], {"cnn": 1, "mlp": 2}[c["model"]],
                     f'{c["endpoint"]}{c["model"]}',
                     c["profile"], c["rate_mbps"], c["n"], c["predicted_s"],
                     c["observed_mean_s"], c["observed_max_s"], c["observed_mean_s"] / c["predicted_s"],
                     f"deadline_validation2.json:per_config[{k}]"])
    write("fig4_deadline_scatter.csv", ["endpoint", "dev_id", "model", "model_id", "grp", "profile", "mbps", "n", "pred", "obs", "obsmax", "ratio", "src"], rows)
    rows = []
    L = lines("deadline_validation2.txt")
    for i, l in enumerate(L):
        m = re.match(r"\s*m=([\d.]+): no margin: false feasible (\d+)/(\d+), false infeasible (\d+)/(\d+) \| margin: false feasible (\d+)/(\d+), false infeasible (\d+)/(\d+)", l)
        if m:
            g = [float(x) for x in m.groups()]
            n = 432.0
            rows.append([g[0], 100 * g[1] / n, 100 * g[3] / n, 100 * g[5] / n, 100 * g[7] / n, f"deadline_validation2.txt:{i+1}"])
    write("fig4_deadline_margin_tmp.csv", ["mult", "late_nomargin", "missed_nomargin", "late_margin", "missed_margin", "src"], rows)

    os.replace(os.path.join(HERE, "fig4_deadline_margin_tmp.csv"), os.path.join(HERE, "fig4_deadline_margin.csv"))
    # per-attempt observed/predicted completion in physical FL episodes (passes 3-5)
    rows = []
    order = {"pi3": 0, "pi4": 1, "pi5": 2, "ws_cpu": 3, "ws_gpu": 4}
    for f in ["RESULTS_pass3.txt", "RESULTS_pass4.txt", "RESULTS_pass5.txt"]:
        L = lines(f)
        e = 0
        for i, l in enumerate(L):
            if "observed/predicted completion per attempt" in l or "per-attempt observed / predicted completion" in l:
                e += 1
                for dev, val in re.findall(r"'(\w+)': '([^']*)'", l):
                    m = re.search(r"mean ratio ([\d.]+)", val) or re.match(r"([\d.]+) \(n", val)
                    n = re.search(r"n (\d+)", val).group(1)
                    rows.append([dev, order[dev], f[8:13], int(f[12]), e, float(m.group(1)), int(n), f"{f}:{i+1}"])
    write("fig4_device_ratio.csv", ["device", "dev_x", "pass", "pnum", "experiment", "ratio", "attempts", "src"], rows)


# ---------------------------------------------------------------- Fig. 5
def fig5():
    R3, R4, R5 = "RESULTS_pass3.txt", "RESULTS_pass4.txt", "RESULTS_pass5.txt"
    spec = [  # label, family, file, section, physical key, replay key, episodes
        ("Costs: FMNIST (P3)", "cost", R3, "experiment 'cost'", "physical: greedy_measured - greedy_nominal (AUC)", "replay: greedy_measured - greedy_nominal (AUC)", 6),
        ("Costs: FMNIST (P4)", "cost", R4, "experiment cost", "physical proxy - proxy_nominal: AUC", "replay   proxy - proxy_nominal: AUC", 12),
        ("Costs: FEMNIST (P5)", "cost", R5, "--- fem_cost", "physical proxy - proxy@nominal: AUC", "replay   proxy - proxy@nominal: AUC", 8),
        ("Learned: noise 80pct (P3)", "signal", R3, "experiment 'signal'", "physical: greedy_learned - greedy_measured (AUC)", "replay: greedy_learned - greedy_measured (AUC)", 4),
        ("Learned: noise 80pct (P4)", "signal", R4, "experiment signal_q80", "physical lcval+div - proxy: AUC", "replay   lcval+div - proxy: AUC", 12),
        ("P3 signal: noise 80pct (P4)", "signal", R4, "experiment signal_q80", "physical learned3 - proxy: AUC", "replay   learned3 - proxy: AUC", 12),
        ("Learned: noise 30pct (P4)", "signal", R4, "experiment signal_n30", "physical lcval+div - proxy: AUC", "replay   lcval+div - proxy: AUC", 12),
        ("Learned: skew (P4)", "signal", R4, "experiment skew", "physical lcval+div - proxy: AUC", "replay   lcval+div - proxy: AUC", 16),
        ("P3 signal: skew (P4)", "outlier", R4, "experiment skew", "physical learned3 - proxy: AUC", "replay   learned3 - proxy: AUC", 16),
        ("Learned: FEMNIST (P5)", "signal", R5, "--- fem_signal", "physical lcval+div - proxy: AUC", "replay   lcval+div - proxy: AUC", 8),
        ("FEMNIST-fitted (P5)", "signal", R5, "--- fem_signal", "physical m:fem+div - proxy: AUC", "replay   m:fem+div - proxy: AUC", 8),
        ("Loss rule: FEMNIST (P5)", "signal", R5, "--- fem_signal", "physical rule:excl:2.0+div - proxy: AUC", "replay   rule:excl:2.0+div - proxy: AUC", 8),
        ("Learned - rule: FEMNIST (P5)", "signal", R5, "--- fem_signal", "physical lcval+div - rule:excl:2.0+div: AUC", "replay   lcval+div - rule:excl:2.0+div: AUC", 8),
    ]
    rows = []
    for lab, fam, f, sec, kp, kr, n in spec:
        pm, pl, ph, ps = ci_after(f, kp, sec)
        rm, rl, rh, rs = ci_after(f, kr, sec)
        rows.append([lab, fam, {"cost": 1, "signal": 2, "outlier": 3}[fam], n, pm, pl, ph, rm, rl, rh, ps, rs])
    write("fig5_phys_replay.csv", ["label", "family", "fid", "episodes", "phys", "phys_lo", "phys_hi", "rep", "rep_lo", "rep_hi", "src_phys", "src_rep"], rows)


# ---------------------------------------------------------------- Fig. 6
def fig6():
    L = lines("RESULTS_pass2.txt")
    rows = []
    for i, l in enumerate(L):
        m = re.match(r"\s*(random|nsga2_pymoo|mopso|qlognehvi)\s+runs 8:(.*)\|", l)
        if m:
            for n, mu, sd in re.findall(r"n=(\d+): ([\d.]+) \(([\d.]+)\)", m.group(2)):
                mid = ["random", "nsga2_pymoo", "mopso", "qlognehvi"].index(m.group(1))
                rows.append([m.group(1), mid, int(n), float(mu), float(sd), f"RESULTS_pass2.txt:{i+1}"])
    write("fig6_hv.csv", ["method", "mid", "evals", "hv", "sd", "src"], rows)
    rows = []
    for k, meth in enumerate(["random", "nsga2_pymoo", "mopso", "qlognehvi"]):
        m, lo, hi, s = ci_after("RESULTS_pass2.txt", f"{meth}: F1 held-out AUC - anchor")
        rows.append([meth, k, "pass2", 2, k - 0.12, m, lo, hi, s])
        m, lo, hi, s = ci_after("RESULTS_pass3.txt", f"{meth}: noise-aware F1 held-out AUC - anchor")
        rows.append([meth, k, "pass3", 3, k + 0.12, m, lo, hi, s])
    write("fig6_finalists.csv", ["method", "order", "pass", "pnum", "xpos", "mean", "lo", "hi", "src"], rows)
    # (c) every search / planning / RL contrast
    rows = []
    def add(kind, lab, t, split):
        rows.append([kind, lab, t[0], t[1], t[2], split, t[3]])
    add(1, "CNN", ci_after("RESULTS_pass2.txt", "2 search: cpsat_1round - greedy_measured (AUC)", "cnn_ordinary"), "held-out")
    add(1, "MLP", ci_after("RESULTS_pass2.txt", "2 search: cpsat_1round - greedy_measured (AUC)", "mlp_ordinary"), "held-out")
    for r in ["ordinary", "skew", "quality", "skew_quality"]:
        add(1, f"{r} proxy", ci_after("RESULTS_pass3.txt", "search with the proxy signal: cpsat_proxy - greedy_proxy", f"regime {r} ("), "held-out")
        add(1, f"{r} learned", ci_after("RESULTS_pass3.txt", "search with the learned signal: cpsat_learned - greedy_learned", f"regime {r} ("), "held-out")
    for r in ["fem_natural", "fem_noise30", "fem_classdep40"]:
        add(1, r, ci_after("RESULTS_pass5.txt", "CP-SAT - Greedy with m:fem", f"  {r} "), "held-out")
    for g in "ABC":
        add(2, f"duty {g}", report_ci("arcsopt_pass2_report_2026-11-23.md", f"| {g} | ", 0), "development")
        add(3, f"duty {g}", report_ci("arcsopt_pass2_report_2026-11-23.md", f"| {g} | ", 1), "development")
    L = lines("RESULTS_pass3.txt")
    i = next(i for i, l in enumerate(L) if "planning/RL gate with the learned signal" in l)
    for kind, key in [(2, "planner_H6_learned"), (3, "oracle_planner_H6_learned")]:
        m = re.search(r"'" + key + r"': \(" + NUM + ", " + NUM + ", " + NUM + r"\)", L[i])
        add(kind, "duty + quality learned", (fnum(m.group(1)), fnum(m.group(2)), fnum(m.group(3)), f"RESULTS_pass3.txt:{i+1}"), "development")
    add(4, "PPO gamma 0.99", ci_after("dev_eval.txt", "ppo_long - greedy_default (warm start):"), "development")
    add(4, "PPO gamma 0", ci_after("dev_eval.txt", "ppo_myopic - greedy_default (warm start):"), "development")
    cnt = {}
    for r in rows:
        cnt[r[0]] = cnt.get(r[0], 0) + 1
    seen = {}
    for r in rows:
        k = r[0]; j = seen.get(k, 0); seen[k] = j + 1
        centre = {1: 1.05, 2: 2.3, 3: 3.05, 4: 3.7}[k]
        span = {1: 1.0, 2: 0.36, 3: 0.36, 4: 0.12}[k]
        r.insert(1, centre + (j - (cnt[k] - 1) / 2) * span / max(cnt[k] - 1, 1))  # spread x position
    write("fig6_contrasts.csv", ["kind", "xpos", "label", "mean", "lo", "hi", "split", "src"], rows)



# ---------------------------------------------------------------- Fig. 7
NAMES = {"ordinary": "No defect", "skew": "Label skew", "noise30": "Label noise 30\\%", "skew_noise30": "Skew + noise 30\\%",
             "quality80": "Label noise 80\\%", "skew_quality80": "Skew + noise 80\\%", "classdep40": "Class-dep.\\ noise 40\\%",
             "skew_classdep40": "Skew + class-dep.\\ 40\\%", "featperm": "Pixel permutation", "skew_featperm": "Skew + pixel perm.",
             "dup": "Repeated images (lower loss)", "skew_dup": "Skew + repeated images", "remap": "Label remap", "skew_remap": "Skew + label remap",
             "fem_natural": "FEMNIST writers only", "fem_noise30": "FEMNIST + noise 30\\%", "fem_classdep40": "FEMNIST + class-dep.\\ 40\\%"}


P4REG = ["ordinary", "skew", "noise30", "skew_noise30", "quality80", "skew_quality80", "classdep40", "skew_classdep40", "featperm", "skew_featperm"]


def fig7():
    R4, R5 = "RESULTS_pass4.txt", "RESULTS_pass5.txt"
    rows = []
    for r in P4REG:
        sec = f"--- {r}:"
        h = ci_after(R4, "headroom oracle - proxy", sec)
        g = ci_after(R4, "lcval-div  - proxy", sec)
        pr = ci_after(R4, "proxy - random_feasible", sec)
        rows.append(["fmnist", r, "pass4", *h[:3], *g[:3], "nan", "nan", "nan", *pr[:3], h[3], g[3], pr[3]])
    for r in ["dup", "skew_dup", "remap", "skew_remap"]:
        h = ci_line(R5, rf"^\s+{r}\s+headroom oracle-proxy", "headroom oracle-proxy")
        g = ci_line(R5, rf"^\s+{r}\s+lcval\+div-proxy", "lcval+div-proxy")
        ru = ci_line(R5, rf"^\s+{r}\s+lcval\+div-proxy", "rule-proxy")
        pr = ci_line(R5, rf"^\s+{r}\s+headroom oracle-proxy", "proxy-random")
        rows.append(["fmnist", r, "pass5", *h[:3], *g[:3], *ru[:3], *pr[:3], h[3], g[3], pr[3]])
    for r in ["fem_natural", "fem_noise30", "fem_classdep40"]:
        sec = f"  {r} "
        h = ci_after(R5, "headroom", sec)
        g = ci_after(R5, "lcval+div          - proxy", sec)
        ru = ci_after(R5, "rule:excl:2.0+div  - proxy", sec)
        pr = ci_after(R5, "proxy-random", sec)
        rows.append(["femnist", r, "pass5", *h[:3], *g[:3], *ru[:3], *pr[:3], h[3], g[3], pr[3]])
    out = []
    for k, r in enumerate(rows):
        y = k + (0.7 if k >= 10 else 0) + (0.7 if k >= 14 else 0)
        out.append([NAMES[r[1]], y, k] + r)
    rows = out
    # recovered share of the headroom, as computed in the pass reports on matched pairs
    share = []
    for r in rows:
        src = r[-2]  # src_learned
        f, ln = src.split(":")
        L = lines(f)
        m = re.search(r"share of headroom (-?\d+)%", L[int(ln) - 1])
        if m:
            share.append([r[0], r[1], int(m.group(1)), src])
    write("fig7_share.csv", ["label", "ypos", "share", "src"], share)
    write("fig7_headroom.csv", ["label", "ypos", "row", "data", "regime", "pass", "head", "head_lo", "head_hi", "learned", "learned_lo", "learned_hi",
                                "rule", "rule_lo", "rule_hi", "proxy_rand", "pr_lo", "pr_hi", "src_head", "src_learned", "src_pr"], rows)


# ---------------------------------------------------------------- Fig. 8
def fig8():
    R5 = "RESULTS_pass5.txt"
    L = lines(R5)
    rows = []
    pooled = [
        ("Loss rule", "rule-proxy", "POOLED ten pass-4 regimes: lcval+div-proxy"),
        ("Learned signal", "lcval+div-proxy", "POOLED ten pass-4 regimes: lcval+div-proxy"),
        ("FLTrust score", "prior-proxy", "POOLED ten pass-4 regimes, FLTrust score as selection"),
        ("ClipFL-style", "prior-proxy", "POOLED ten pass-4 regimes, ClipFL-style"),
        ("FLTrust aggregation", "prior-proxy", "POOLED ten pass-4 regimes, FLTrust aggregation"),
    ]
    for k, (lab, key, sec) in enumerate(pooled):
        m, lo, hi, s = ci_after(R5, key, sec)
        rows.append([lab, k, {"Loss rule": 4, "FLTrust score": 4, "Learned signal": 5}.get(lab, 7), m, lo, hi, s])
    write("fig8_pooled.csv", ["method", "order", "fid", "mean", "lo", "hi", "src"], rows)
    rows = []
    regs = P4REG + ["dup", "skew_dup", "remap", "skew_remap"]
    for k, r in enumerate(regs):
        sec = f"  {r} "
        m, lo, hi, s = ci_after(R5, "lcval+div-rule", sec)
        i = int(s.split(":")[1]) - 1
        p = re.search(r"Holm p ([\d.<]+)", L[i]).group(1)
        sig = 1 if float(p.replace("<", "")) < 0.05 else 0
        plain = ["ordinary", "noise30", "quality80", "classdep40", "featperm", "dup", "remap"]
        ypos = plain.index(r) if r in plain else 7.7 + ["skew", "skew_noise30", "skew_quality80", "skew_classdep40", "skew_featperm", "skew_dup", "skew_remap"].index(r)
        rows.append([r, NAMES[r], k, ypos, m, lo, hi, p, sig, s])
    rows.sort(key=lambda r: r[3])
    write("fig8_diff.csv", ["regime", "label", "order", "ypos", "mean", "lo", "hi", "holm_p", "sig", "src"], rows)


# ---------------------------------------------------------------- overview figure
def overview():
    ct = json.load(open(os.path.join(SRC, "cost_table2.json")))["cnn"]
    names = {"ws_gpu": "RTX PRO 4000", "ws_cpu": "Xeon W-2123", "pi5": "RPi 5", "pi4": "RPi 4B", "pi3": "RPi 3B+"}
    rows = [[names[d], k, ct["tiers"][d]["train_s"], f"cost_table2.json:cnn.tiers.{d}.train_s"]
            for k, d in enumerate(["ws_gpu", "ws_cpu", "pi5", "pi4", "pi3"])]
    write("overview_train.csv", ["device", "order", "train_s", "src"], rows)
    rows = [[p, k, ct["frame_bytes"][p], ct["frame_bytes"][p] / 1e3, f"cost_table2.json:cnn.frame_bytes.{p}"]
            for k, p in enumerate(["FP32", "INT8", "INT4"])]
    write("overview_bytes.csv", ["profile", "order", "bytes", "kB", "src"], rows)
    R2, R5 = "RESULTS_pass2.txt", "RESULTS_pass5.txt"
    g = [("measured costs", ci_after(R2, "1 profiling: greedy_measured - greedy_simple (AUC)", "cnn_ordinary")),
         ("exact search", ci_after(R2, "2 search: cpsat_1round - greedy_measured (AUC)", "cnn_ordinary")),
         ("loss rule", ci_after(R5, "rule-proxy", "POOLED ten pass-4 regimes: lcval+div-proxy")),
         ("learned over rule", ci_after(R5, "lcval+div-rule", "POOLED ten pass-4 regimes: lcval+div-proxy"))]
    write("overview_gains.csv", ["step", "order", "mean", "lo", "hi", "src"], [[n, k, *t] for k, (n, t) in enumerate(g)])


if __name__ == "__main__":
    fig1(); fig4(); fig5(); fig6(); fig7(); fig8(); overview()
