"""Pass-6 analysis of the frozen families (manifests part A and part B) from the per-seed run files. Prints tables and writes out/summary6.json.
Sections: headroom on 20 pairs; F privacy-compatible rule; B Oort with safeguards; G scoring time charged; C scale; D CIFAR-10 / ResNet-18; systems metrics of the signal layers.
TAA = time-averaged accuracy (the 'auc' field of the run files)."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib6 import *
P4D = os.path.expanduser("~/mlsys-arcs/pass4/out/heldout"); P5D = os.path.expanduser("~/mlsys-arcs/pass5/out/runs/heldout"); OUT = {}
P4 = ["ordinary", "skew", "quality80", "skew_quality80", "noise30", "skew_noise30", "classdep40", "skew_classdep40", "featperm", "skew_featperm"]; NEW = ["dup", "skew_dup", "remap", "skew_remap"]; FEM = ["fem_natural", "fem_noise30", "fem_classdep40"]; RULE = "rule:excl:2.0+div"; OS = "oort:c0.95:b10"
def verdict(d): m, lo, hi, *_ = ci(d); return "HELPS" if (m >= 1.0 and lo > 0) else "HURTS" if hi < 0 else "no clear effect"
def rd(path, key="auc"): return json.load(open(path))[key] if os.path.exists(path) else None
def get(src, reg, arm, seeds, key="auc"):
    """src: 'p4' frozen pass-4 files, 'p5' frozen pass-5 files, 'p6' pass-6 files, 'h4'/'h5' pass-6 oracle runs for the second ten pairs."""
    out = {}
    for s in seeds:
        f = {"p4": f"{P4D}/{reg}__{arm.replace('+', '-')}__s{s}.json", "p5": f"{P5D}/{reg}__{fn(arm)}__s{s}.json", "p6": f"{H}/out/runs/heldout/{reg}__{fn(arm)}__s{s}.json", "h4": f"{H}/out/runs/headroom20/p4__{reg}__oracle__s{s}.json", "h5": f"{H}/out/runs/headroom20/p5__{reg}__oracle__s{s}.json"}[src]; v = rd(f, key)
        if v is not None: out[s] = v
    return out
def dd(a, b, seeds=None): ks = [s for s in (seeds or a) if s in a and s in b]; return np.array([100 * (a[s] - b[s]) for s in ks])
def pooled(ds): n = min(len(d) for d in ds); return np.mean([d[:n] for d in ds], 0) if n else np.array([])
def rec(key, d, **kw):
    if len(d) > 1: m, lo, hi, sd, n, p = ci(d); OUT[key] = dict(mean=float(m), lo=float(lo), hi=float(hi), sd=float(sd), n=int(n), p=float(p), verdict=verdict(d), **kw)

# ------------------------------------------------------------------ headroom on all 20 pairs
print("=== Headroom and recovered share on 10 pairs (as frozen in passes 4-5) and on all 20 pairs; share = mean(arm - proxy) / mean(oracle - proxy) on the same pairs")
S4 = range(9600, 9620); S5 = range(9800, 9820)
for reg in P4:
    px = get("p4", reg, "greedy_proxy", S4); orc = {**get("p4", reg, "oracle_value", S4), **get("h4", reg, "oracle", S4)}; h10 = dd(orc, px, range(9600, 9610)); h20 = dd(orc, px, S4)
    if len(h20) < 11: print(f"  {reg:16s} (20-pair oracle incomplete: {len(h20)})"); continue
    line = f"  p4 {reg:16s} headroom 10: {h10.mean():5.2f}  20: {fmt(h20)}"; rec(f"head20|p4|{reg}", h20, head10=float(h10.mean()))
    for arm, nm in (("greedy_lcval-div", "learned"), ("greedy_learned3", "p3sig")):
        a = get("p4", reg, arm, S4); g10 = dd(a, px, range(9600, 9610)); g20 = dd(a, px, S4); line += f" | {nm} share 10: {100*g10.mean()/h10.mean():4.0f}%  20: {100*g20.mean()/h20.mean():4.0f}%"; OUT[f"share|p4|{reg}|{nm}"] = dict(share10=float(g10.mean() / h10.mean()), share20=float(g20.mean() / h20.mean()), gain20=float(g20.mean()))
    print(line)
for reg in P4 + NEW + FEM:
    px = get("p5", reg, "proxy", S5); orc = {**get("p5", reg, "oracle", S5), **get("h5", reg, "oracle", S5)} if reg not in P4 else None
    if orc is None or len(dd(orc, px, S5)) < 11: continue
    h10 = dd(orc, px, range(9800, 9810)); h20 = dd(orc, px, S5); line = f"  p5 {reg:16s} headroom 10: {h10.mean():5.2f}  20: {fmt(h20)}"; rec(f"head20|p5|{reg}", h20, head10=float(h10.mean()))
    for arm, nm in (("lcval+div", "learned"), (RULE, "rule"), ("m:fem+div", "femfit")):
        a = get("p5", reg, arm, S5)
        if len(a) < 20: continue
        g10 = dd(a, px, range(9800, 9810)); g20 = dd(a, px, S5); line += f" | {nm} share 10: {100*g10.mean()/h10.mean():4.0f}%  20: {100*g20.mean()/h20.mean():4.0f}%"; OUT[f"share|p5|{reg}|{nm}"] = dict(share10=float(g10.mean() / h10.mean()), share20=float(g20.mean() / h20.mean()), gain20=float(g20.mean()))
    print(line)

# ------------------------------------------------------------------ F: privacy-compatible rule (no validation set, no update inspection)
print("\n=== Family F: loss rule WITHOUT the coverage step (uses only the client-reported mean loss) minus proxy; pass-5 pairs 9800-9819; Holm over 17")
rows = []
for reg in P4 + NEW + FEM:
    px6 = get("p6", reg, "proxy", S5); r6 = get("p6", reg, "rule:excl:2.0", S5); d = dd(r6, px6, S5)
    if len(d) < 20: continue
    px5 = get("p5", reg, "proxy", S5); rows.append((reg, d, dd(get("p5", reg, RULE, S5), px5, S5), dd(get("p5", reg, "lcval+div", S5), px5, S5), dd(px6, px5, S5)))
if rows:
    adj = holm([ci(r[1])[5] for r in rows])
    for (reg, d, rdv, lc, chk), p in zip(rows, adj):
        hk = OUT.get(f"head20|p4|{reg}") or OUT.get(f"head20|p5|{reg}"); sh = f" | share of 20-pair headroom {100*d.mean()/hk['mean']:4.0f}%" if hk and hk["mean"] >= 1 else ""
        print(f"  {reg:16s} rule(no coverage)-proxy {fmt(d)} {verdict(d):15s} Holm p {p:.3f} | frozen pass-5: rule+coverage {rdv.mean():+6.2f}, lcval+div {lc.mean():+6.2f} | proxy pass-6 minus pass-5 {chk.mean():+5.2f}{sh}"); rec(f"F|{reg}", d, holm_p=float(p), rule_div=float(rdv.mean()), lcval=float(lc.mean()))
    R10 = [r for r in rows if r[0] in P4]
    if len(R10) == 10:
        a, b, c, k = pooled([r[1] for r in R10]), pooled([r[2] for r in R10]), pooled([r[3] for r in R10]), pooled([r[4] for r in R10]); hm = np.mean([OUT[f"head20|p4|{r}"]["mean"] for r in P4 if f"head20|p4|{r}" in OUT] or [np.nan])
        print(f"  POOLED ten pass-4 regimes: rule without coverage {fmt(a)} | frozen rule+coverage {b.mean():+.2f} | frozen lcval+div {c.mean():+.2f} | = {100*a.mean()/c.mean():.0f}% of the learned gain, {100*a.mean()/hm:.0f}% of the pass-4 20-pair headroom ({hm:.2f}) | proxy consistency pass-6 minus pass-5 {fmt(k)}"); rec("F|pooled", a, rule_div=float(b.mean()), lcval=float(c.mean()), proxy_consistency=float(k.mean()))

# ------------------------------------------------------------------ B: Oort with safeguards
print("\n=== Family B: Oort with its published safeguards (selected on dev: cut-off 0.95, blacklist 10; 'oort' = public defaults) under the common decoder; pairs 9800-9819; Holm over 17")
rows = []
for reg in P4 + NEW + FEM:
    px6 = get("p6", reg, "proxy", S5); d = dd(get("p6", reg, OS, S5), px6, S5); d0 = dd(get("p6", reg, "oort", S5), px6, S5)
    if len(d) < 20: continue
    px5 = get("p5", reg, "proxy", S5); rows.append((reg, d, d0, dd(get("p5", reg, "lcval+div", S5), px5, S5), dd(get("p5", reg, RULE, S5), px5, S5), dd(get("p5", reg, "fltrust", S5), px5, S5)))
if rows:
    adj = holm([ci(r[1])[5] for r in rows])
    for (reg, d, d0, lc, ru, ft), p in zip(rows, adj):
        b6 = np.mean(list(get("p6", reg, OS, S5, "bad_share_of_successes").values())); bp = np.mean(list(get("p6", reg, "proxy", S5, "bad_share_of_successes").values()))
        print(f"  {reg:16s} Oort-proxy {fmt(d)} {verdict(d):15s} Holm p {p:.3f} | public defaults {d0.mean():+6.2f} | frozen: lcval+div {lc.mean():+6.2f} rule {ru.mean():+6.2f}" + (f" FLTrust score {ft.mean():+6.2f}" if len(ft) else "") + f" | defective share of accepted updates: proxy {bp:.2f} Oort {b6:.2f}"); rec(f"B|{reg}", d, holm_p=float(p), defaults=float(d0.mean()), lcval=float(lc.mean()), rule=float(ru.mean()), bad_proxy=float(bp), bad_oort=float(b6))
    R10 = [r for r in rows if r[0] in P4]
    if len(R10) == 10:
        o, o0, lc, ru, ft = (pooled([r[j] for r in R10]) for j in (1, 2, 3, 4, 5)); print(f"  POOLED ten pass-4 regimes: Oort (selected) {fmt(o)} | Oort (public defaults) {fmt(o0)} | frozen lcval+div {lc.mean():+.2f}, rule {ru.mean():+.2f}, FLTrust score {ft.mean():+.2f}")
        adj3 = holm([ci(x - o)[5] for x in (lc, ru, ft)])
        for nm, x, p in zip(("lcval+div", "loss rule", "FLTrust score"), (lc, ru, ft), adj3): print(f"     {nm:13s} minus Oort {fmt(x - o)} Holm p {p:.3f}"); rec(f"B|pooled|{nm}-oort", x - o, holm_p=float(p))
        print(f"     Oort closes {100*o.mean()/lc.mean():.0f}% of the gap between the loss-seeking proxy and the learned signal (public defaults: {100*o0.mean()/lc.mean():.0f}%)"); rec("B|pooled|oort", o, share_of_learned=float(o.mean() / lc.mean())); rec("B|pooled|oort_defaults", o0, share_of_learned=float(o0.mean() / lc.mean()))
AB = ["ordinary", "skew", "quality80", "noise30", "classdep40", "featperm"]; ABL = {"oort:c0.95": "no blacklist", "oort:c0.95:b10:-clip": "no clipping", "oort:c0.95:b10:-sample": "no probabilistic sampling", "oort:c0.95:b10:-sys": "no duration penalty / pacer", "oort:c0.95:b10:-explore": "no exploration", "oort:none": "none of the safeguards"}
ab = {a: [dd(get("p6", r, a, S5), get("p6", r, OS, S5), S5) for r in AB] for a in ABL}
if all(len(x) == 20 for v in ab.values() for x in v):
    adj = holm([ci(pooled(v))[5] for v in ab.values()]); base = pooled([dd(get("p6", r, OS, S5), get("p6", r, "proxy", S5), S5) for r in AB]); print(f"  Ablations, pooled over six regimes (selected Oort minus proxy there: {fmt(base)}); Holm over 6")
    for (a, nm), p in zip(ABL.items(), adj):
        x = pooled(ab[a]); print(f"     {nm:28s} minus selected Oort {fmt(x)} Holm p {p:.3f} | per regime " + " ".join(f"{r}:{v.mean():+.1f}" for r, v in zip(AB, ab[a]))); rec(f"B|ablation|{nm}", x, holm_p=float(p), per_regime={r: float(v.mean()) for r, v in zip(AB, ab[a])})
    x = pooled(ab["oort:none"]); print(f"     => removing all safeguards loses {-x.mean():.2f} pp of Oort's {base.mean():.2f} pp advantage over the loss-seeking proxy in these regimes ({100*-x.mean()/base.mean():.0f}%)")

# ------------------------------------------------------------------ G: server scoring time charged inside the round deadline
print("\n=== Family G: measured server scoring time (CPU, worst case) charged inside the round deadline; pairs 9800-9819, ten pass-4 regimes")
for arm, ch in (("lcval+div", "lcval+div@charge:0.360"), ("fltrust", "fltrust@charge:0.167")):
    ds = [dd(get("p6", r, ch, S5), get("p6", r, arm, S5), S5) for r in P4]
    if not all(len(d) == 20 for d in ds): print(f"  {arm}: incomplete"); continue
    x = pooled(ds); g = pooled([dd(get("p6", r, ch, S5), get("p6", r, "proxy", S5), S5) for r in P4]); g0 = pooled([dd(get("p6", r, arm, S5), get("p6", r, "proxy", S5), S5) for r in P4])
    print(f"  {arm:10s} charged minus uncharged {fmt(x)} | gain over proxy: uncharged {fmt(g0)}, charged {fmt(g)} | per regime " + " ".join(f"{r}:{d.mean():+.2f}" for r, d in zip(P4, ds))); rec(f"G|{arm}", x, gain_uncharged=float(g0.mean()), gain_charged=float(g.mean()), gain_charged_lo=float(ci(g)[1]), gain_charged_hi=float(ci(g)[2]))

# ------------------------------------------------------------------ C: scale
print("\n=== Family C: 100 and 200 clients, K = 10 and 20 (real 4G/LTE bandwidth dynamics); pairs 10000-10019")
SC = range(10000, 10020); t1 = []; t2 = []; t3 = []
for N in (100, 200):
    for K in (10, 20):
        r = f"n{N}k{K}_ordinary"; px = get("p6", r, "proxy", SC); a = dd(px, get("p6", r, "proxy@nominal", SC), SC); b = dd(get("p6", r, "cpsat:proxy", SC), px, SC)
        if len(a) == 20: t1.append((r, a)); t2.append((r + " cpsat:proxy-proxy", b)); mp = np.mean(list(get("p6", r, "proxy", SC, "sys").values()) and [v["miss_rate"] for v in get("p6", r, "proxy", SC, "sys").values()]); mn = np.mean([v["miss_rate"] for v in get("p6", r, "proxy@nominal", SC, "sys").values()]); OUT[f"C|miss|{r}"] = dict(measured=float(mp), nominal=float(mn))
        r = f"n{N}k{K}_noise30"; c = dd(get("p6", r, "cpsat:lcval", SC), get("p6", r, "lcval", SC), SC)
        if len(c) == 20: t2.append((r + " cpsat:lcval-lcval", c))
        for nm in ("noise30", "classdep40"):
            r = f"n{N}k{K}_{nm}"; px = get("p6", r, "proxy", SC)
            for arm in ("lcval+div", RULE, "fltrust", OS):
                d = dd(get("p6", r, arm, SC), px, SC)
                if len(d) == 20: t3.append((r, arm, d))
if t1:
    adj = holm([ci(d)[5] for _, d in t1])
    for (r, d), p in zip(t1, adj): m = OUT.get(f"C|miss|{r}", {}); print(f"  C1 cost   {r:18s} measured - nominal {fmt(d)} {verdict(d):15s} Holm p {p:.3f} | deadline miss rate {100*m.get('measured', np.nan):.1f}% vs {100*m.get('nominal', np.nan):.1f}%"); rec(f"C1|{r}", d, holm_p=float(p))
if t2:
    adj = holm([ci(d)[5] for _, d in t2])
    for (r, d), p in zip(t2, adj): print(f"  C2 search {r:34s} {fmt(d)} {verdict(d):15s} Holm p {p:.3f}"); rec(f"C2|{r}", d, holm_p=float(p))
    for N in (100, 200):
        for K in (10, 20):
            r = f"n{N}k{K}_ordinary"; dm = [v["decision_ms_median"] for v in get("p6", r, "cpsat:proxy", SC, "sys").values()]; gm = [v["decision_ms_median"] for v in get("p6", r, "proxy", SC, "sys").values()]
            if dm: print(f"     decision time {r}: CP-SAT {np.median(dm):.0f} ms, greedy {np.median(gm):.1f} ms"); OUT[f"C2|decision|{r}"] = dict(cpsat_ms=float(np.median(dm)), greedy_ms=float(np.median(gm)))
if t3:
    adj = holm([ci(d)[5] for _, _, d in t3])
    for r in sorted({x[0] for x in t3}, key=lambda s: (s.split("_")[1], s)):
        px = get("p6", r, "proxy", SC); orc = get("p6", r, "oracle", SC); h = dd(orc, px, SC); rn = dd(px, get("p6", r, "random", SC), SC); line = f"  C3 quality {r:20s} proxy-random {rn.mean():+5.2f}" + (f" | sampled-pool headroom {fmt(h)}" if len(h) > 5 else "")
        if len(h) > 5: rec(f"C3|head|{r}", h)
        for (rr, arm, d), p in zip(t3, adj):
            if rr == r: line += f" | {arm.split(':')[0].replace('+div','')} {d.mean():+5.2f} [{ci(d)[1]:+.2f},{ci(d)[2]:+.2f}] {verdict(d)[:5]} p{p:.3f}" + (f" ({100*dd(get('p6', r, arm, SC), px, list(orc)).mean()/h.mean():.0f}%)" if len(h) > 5 and h.mean() >= 1 else ""); rec(f"C3|{r}|{arm}", d, holm_p=float(p))
        print(line)

# ------------------------------------------------------------------ D: CIFAR-10 / pretrained ResNet-18
print("\n=== Family D: CIFAR-10, pretrained ResNet-18 (11.17 M values; frames 44.7 / 11.2 / 5.6 MB); pairs 10200-10219")
SD = range(10200, 10220); px = get("p6", "cifarp_ordinary", "proxy", SD); a = dd(px, get("p6", "cifarp_ordinary", "proxy@nominal", SD), SD)
if len(a) == 20:
    sy = lambda arm, k: np.mean([v[k] for v in get("p6", "cifarp_ordinary", arm, SD, "sys").values()]); print(f"  cost: measured - nominal {fmt(a)} {verdict(a)} | deadline miss rate {100*sy('proxy','miss_rate'):.1f}% vs {100*sy('proxy@nominal','miss_rate'):.1f}% | wasted bytes {100*sy('proxy','wasted_share'):.1f}% vs {100*sy('proxy@nominal','wasted_share'):.1f}% | proxy TAA {100*np.mean(list(px.values())):.2f}"); rec("D|cost", a, miss_measured=float(sy('proxy','miss_rate')), miss_nominal=float(sy('proxy@nominal','miss_rate')), wasted_measured=float(sy('proxy','wasted_share')), wasted_nominal=float(sy('proxy@nominal','wasted_share')))
    b = dd(get("p6", "cifarp_ordinary", "cpsat:proxy", SD), px, SD); print(f"  search: cpsat:proxy - proxy {fmt(b)} {verdict(b)} | proxy - random {fmt(dd(px, get('p6', 'cifarp_ordinary', 'random', SD), SD))}"); rec("D|search|proxy", b)
c = dd(get("p6", "cifarp_noise30", "cpsat:lcval", SD), get("p6", "cifarp_noise30", "lcval", SD), SD)
if len(c) == 20: print(f"  search: cpsat:lcval - lcval (noise 30%) {fmt(c)} {verdict(c)}"); rec("D|search|lcval", c)
rows = [(r, arm, dd(get("p6", r, arm, SD), get("p6", r, "proxy", SD), SD)) for r in ("cifarp_noise30", "cifarp_quality80") for arm in ("lcval+div", RULE, "fltrust", OS)]; rows = [x for x in rows if len(x[2]) == 20]
if rows:
    adj = holm([ci(x[2])[5] for x in rows])
    for r in ("cifarp_noise30", "cifarp_quality80"):
        px = get("p6", r, "proxy", SD); orc = get("p6", r, "oracle", SD); h = dd(orc, px, SD); rn = dd(px, get("p6", r, "random", SD), SD); print(f"  {r}: proxy TAA {100*np.mean(list(px.values())):.2f} | proxy - random {fmt(rn)}" + (f" | sampled-pool headroom {fmt(h)}" if len(h) > 5 else " | oracle incomplete"))
        if len(h) > 5: rec(f"D|head|{r}", h)
        for (rr, arm, d), p in zip(rows, adj):
            if rr == r: print(f"      {arm:18s} - proxy {fmt(d)} {verdict(d):15s} Holm p {p:.3f}" + (f" | share {100*dd(get('p6', r, arm, SD), px, list(orc)).mean()/h.mean():.0f}%" if len(h) > 5 and h.mean() >= 1 else "")); rec(f"D|{r}|{arm}", d, holm_p=float(p))

# ------------------------------------------------------------------ systems metrics of the value-signal layers
print("\n=== Systems metrics of the value-signal layers (pass-6 instrumented runs, pairs 9800-9819)")
for reg in ("ordinary", "noise30", "quality80"):
    for arm in ("random", "proxy", "rule:excl:2.0", RULE, "fltrust", "lcval+div", OS):
        v = list(get("p6", reg, arm, S5, "sys").values()); a = get("p6", reg, arm, S5)
        if len(v) < 20: continue
        g = lambda k: [x[k] for x in v if x[k] is not None]; ttt = g("time_to_target_s"); row = dict(taa=100 * np.mean(list(a.values())), round_med=np.median(g("round_s_median")), round_p95=np.median(g("round_s_p95")), miss=100 * np.mean(g("miss_rate")), sent_mb=np.mean(g("bytes_ok")) / 1e6, wasted_mb=np.mean(g("bytes_wasted")) / 1e6, wasted=100 * np.mean(g("wasted_share")), budget=100 * np.mean(g("budget_use")), ttt=float(np.median(ttt)) if len(ttt) >= 10 else None, reached=len(ttt), dec_med=np.median(g("decision_ms_median")), dec_p95=np.median(g("decision_ms_p95")))
        OUT[f"sys|{reg}|{arm}"] = {k: (None if x is None else float(x)) for k, x in row.items()}
        print(f"  {reg:10s} {arm:18s} TAA {row['taa']:.2f} | round s med {row['round_med']:.2f} p95 {row['round_p95']:.2f} | miss {row['miss']:.1f}% | sent {row['sent_mb']:.1f} MB wasted {row['wasted_mb']:.2f} MB ({row['wasted']:.1f}%) | budget {row['budget']:.0f}% | time to 70% {('%.0f s' % row['ttt']) if row['ttt'] else 'n/a'} ({row['reached']}/20) | decision ms med {row['dec_med']:.2f} p95 {row['dec_p95']:.1f}")
json.dump(OUT, open(f"{H}/out/summary6.json", "w"), indent=1)
