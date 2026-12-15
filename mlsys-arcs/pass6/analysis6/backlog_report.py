"""Backlog analyses (POST HOC, replay, held-out seeds): late-update policies (stale admission, partial work), PPO with entropy and longer
training, non-greedy arms at q_INT4 = 0.40 / 0.45, and the other layers at the constrained (10%) and unconstrained (50%) margin.
Paired differences by seed, 95% t intervals, Holm within each group; 'helps' = mean >= 1.0 and interval above 0."""
import sys, os, json, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{H}/aopt6_v5"); from lib6 import ci
R = f"{H}/out/runs"; OUT = {}; fn = lambda s: s.replace("+", "-").replace(":", "_").replace("@", "_at_")
def taa(d, reg, arm, seeds, key=("auc",)):
    v = {}
    for s in seeds:
        for dd in (d if isinstance(d, (list, tuple)) else [d]):
            f = f"{R}/{dd}/{reg}__{arm}__s{s}.json"
            if os.path.exists(f): j = json.load(open(f)); v[s] = (100 * j["auc"], 100 * j["final_acc"] if "final_acc" in j else np.nan, 100 * j["failures"] / max(1, j["failures"] + j["successes"]) if "failures" in j else np.nan); break
    return v
def con(A, B, name, grp, extra=None):
    ss = sorted(set(A) & set(B))
    if len(ss) < 5: OUT.setdefault("_missing", []).append(name); return None
    d = np.array([A[s][0] - B[s][0] for s in ss]); m, lo, hi, sd, n, p = ci(d); c = dict(mean=float(m), lo=float(lo), hi=float(hi), p=float(p), pairs=len(ss), helps=bool(m >= 1.0 and lo > 0), a_taa=float(np.mean([A[s][0] for s in ss])), b_taa=float(np.mean([B[s][0] for s in ss])), a_final=float(np.nanmean([A[s][1] for s in ss])), b_final=float(np.nanmean([B[s][1] for s in ss])), a_miss=float(np.nanmean([A[s][2] for s in ss])), b_miss=float(np.nanmean([B[s][2] for s in ss])), group=grp, **(extra or {})); OUT[name] = c; return c
def holm(grp):
    ks = [k for k, v in OUT.items() if isinstance(v, dict) and v.get("group") == grp]; ps = np.array([OUT[k]["p"] for k in ks]); o = np.argsort(ps); m = 0.0
    for r, i in enumerate(o): m = max(m, min(1.0, (len(ks) - r) * ps[i])); OUT[ks[i]]["p_holm"] = float(m)
    for k in ks: c = OUT[k]; print(f"{k:58s} {c['mean']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] pH={c['p_holm']:.3f} n={c['pairs']} | TAA {c['a_taa']:.2f} vs {c['b_taa']:.2f} | final {c['a_final']:.1f} vs {c['b_final']:.1f} | miss {c['a_miss']:.1f} vs {c['b_miss']:.1f}{' HELPS' if c['helps'] and c['p_holm'] < 0.05 else ''}")
S1 = range(9800, 9820); S2 = range(9200, 9220); HO = ["heldout", "heldout_ca"]
# 1. late-update policies: policy minus standard (late update dropped), per arm; and measured minus the cost baselines under each policy
for wl, reg, S1 in (("cnn", "ordinary", range(9800, 9820)), ("resnet", "cifarp_ordinary", range(10200, 10220))):
    for arm in ("proxy", "proxy_at_nominal", "proxy_at_bench20"):
        for pol in ("stale", "partial"): con(taa(HO, f"{reg}_{pol}", arm, S1), taa(HO, reg, arm, S1), f"late|{wl}|{pol}-drop|{arm}", f"late_{wl}_policy")
    for pol in ("", "_stale", "_partial"):
        for b in ("proxy_at_nominal", "proxy_at_bench20"): con(taa(HO, reg + pol, "proxy", S1), taa(HO, reg + pol, b, S1), f"late|{wl}|measured-{b[9:]}|{pol[1:] or 'drop'}", f"late_{wl}_cost")
    holm(f"late_{wl}_policy"); holm(f"late_{wl}_cost")
S1 = range(9800, 9820)
# 2. PPO with entropy bonus / longer training against greedy with measured costs
for reg in ("cnn_ordinary", "duty_A"):
    for a in ("ppo_ent", "ppo_long"): con(taa("heldoutA_ppoent", reg, a, S2), taa("heldoutA_ppoent", reg, "greedy_measured", S2), f"ppo|{reg}|{a}-greedy", "ppo")
holm("ppo")
# 3. non-greedy arms at q_INT4 = 0.40 / 0.45
for q in ("0.40", "0.45"):
    def qa(reg, arm):
        v = {}
        for s in S2:
            f = f"{H}/out/profiles_nongreedy_q{q}/{reg}__{arm}__s{s}.json"
            if os.path.exists(f): j = json.load(open(f)); v[s] = (100 * j["auc"], np.nan, np.nan)
        return v
    for reg in ("cnn_ordinary", "duty_A"):
        for a in ("cpsat_1round", "planner_H6", "tuned_bo"): con(qa(reg, a), qa(reg, "greedy_measured"), f"q{q}|{reg}|{a}-greedy", f"q{q}")
    holm(f"q{q}")
# 4. other layers at margins 10% (constrained) and 50% (unconstrained)
P4 = ["ordinary", "skew", "quality80", "skew_quality80", "noise30", "skew_noise30", "classdep40", "skew_classdep40", "featperm", "skew_featperm"]
for m in (10, 50):
    def pooled(arm):                               # seed -> mean over the ten regimes
        v = {}
        for s in S1:
            x = [taa("heldout_v5", r, f"M{m}-{arm}", [s]).get(s) for r in P4]
            if all(y is not None for y in x): v[s] = tuple(np.mean(x, 0))
        return v
    O = pooled("oort_c0.95_b10")
    for a, nm in (("lcval-div", "learned"), ("rule_excl_2.0-div", "rule"), ("fltrust", "fltrust"), ("proxy", "no_signal")): con(pooled(a), O, f"layers|m{m}|{nm}-oort|pooled10", f"layers_m{m}_signal")
    con(pooled("lcval-div"), pooled("rule_excl_2.0-div"), f"layers|m{m}|learned-rule|pooled10", f"layers_m{m}_signal"); holm(f"layers_m{m}_signal")
    con(taa("heldout_v5", "ordinary", f"M{m}-cpsat_proxy", S1), taa("heldout_v5", "ordinary", f"M{m}-proxy", S1), f"layers|m{m}|cpsat-greedy|ordinary", f"layers_m{m}_solver")
    for a in ("cpsat_1round", "tuned_bo", "tuned_nsga", "tuned_pso", "greedy_simple"): con(taa(f"heldoutA_v5_m{m}", "cnn_ordinary", a, S2), taa(f"heldoutA_v5_m{m}", "cnn_ordinary", "greedy_measured", S2), f"layers|m{m}|{a}-greedy|cnn_ordinary", f"layers_m{m}_solver")
    holm(f"layers_m{m}_solver")
for a in ("cpsat_1round", "tuned_bo", "tuned_nsga", "tuned_pso"): con(taa("heldoutA_v5", "cnn_ordinary", a, S2), taa("heldoutA_v5", "cnn_ordinary", "greedy_measured", S2), f"layers|m5|{a}-greedy|cnn_ordinary", "layers_m5_solver")
holm("layers_m5_solver")
for m in (10, 50): con(taa(f"heldoutA_v5_m{m}", "cnn_ordinary", "greedy_measured", S2), taa("heldoutA_v5", "cnn_ordinary", "greedy_measured", S2), f"layers|greedy m{m}-m5|cnn_ordinary", "layers_margin")
holm("layers_margin"); print("missing:", OUT.get("_missing")); json.dump(OUT, open(f"{H}/out/backlog_summary.json", "w"), indent=1)
