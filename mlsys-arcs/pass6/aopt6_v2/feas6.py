"""Feasibility audit: for each regime, the share of (client, round) slots per device type in which the device is available AND would meet the round
deadline with each upload profile (true completion from the cost table and the trace; no training is run). A device type with share 0 for every
profile is never selectable; the regime is then DEGENERATE with respect to that device type. Usage: feas6.py <gpu> <regime> <seed-from> <seed-to>"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world6 as W
REG = json.load(open(f"{W.HERE}/manifests/REGIMES_v1.json"))["regimes"]; reg = sys.argv[2]; cfg = dict(REG[reg]); cfg.pop("target", None)
if reg.startswith("cifar"): W.use_cifar()
if reg.startswith("fem_"): W.use_femnist()
acc = {}; T = 40
for s in range(int(sys.argv[3]), int(sys.argv[4]) + 1):
    env = W.Env(cfg, s, s, "heldout", f"cuda:{sys.argv[1]}"); D = env.cfg["deadline_s"]
    for i in range(env.N):
        for t in range(T):
            a = acc.setdefault(env.tiers[i], dict(n=0, avail=0, **{p: 0 for p in W.PROF}, comp=[])); a["n"] += 1; av = bool(env.tr["avail"][t, i]); a["avail"] += av
            for p in W.PROF: a[p] += av and env.completion(i, p, t) <= D
            a["comp"].append(float(env.completion(i, "INT4", t)))
out = {d: dict(slots=a["n"], available=a["avail"] / a["n"], **{p: a[p] / a["n"] for p in W.PROF}, int4_completion_median_s=float(np.median(a["comp"])), int4_completion_p10_s=float(np.quantile(a["comp"], 0.1))) for d, a in acc.items()}
json.dump(dict(regime=reg, deadline_s=D, seeds=[int(sys.argv[3]), int(sys.argv[4])], rounds_per_seed=T, tiers=out, degenerate_tiers=[d for d, v in out.items() if max(v[p] for p in W.PROF) == 0]), open(f"{W.HERE}/out/feas_{reg}.json", "w"), indent=1)
print(reg, "deadline", D, {d: {k: round(v[k], 3) for k in ("available", "FP32", "INT8", "INT4")} | {"med_s": round(v["int4_completion_median_s"], 1)} for d, v in sorted(out.items())})
