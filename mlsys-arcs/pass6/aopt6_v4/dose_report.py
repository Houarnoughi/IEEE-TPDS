"""POST HOC load dose-response: the pass-1 background-load process scaled by 0, 0.5, 1, 1.5, 2; arms nominal, benchmark-scaled + 20% margin,
measured; 20 held-out pairs; CNN (regime ordinary) and ResNet-18 (cifarp_ordinary). Paired 95% t intervals; Holm over the five load levels per
workload and contrast. Writes out/dose_summary.json."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib6 import *
OUT = {}; ARM = dict(nominal="proxy@nominal", bench20="proxy@bench20", measured="proxy")
for base, seeds, lab in (("ordinary", range(9800, 9820), "cnn"), ("cifarp_ordinary", range(10200, 10220), "resnet")):
    print("===", base); done = []
    for sc, nm in ((0.0, "_L0"), (0.5, "_L05"), (1.0, ""), (1.5, "_L15"), (2.0, "_L20")):
        R = {}
        for k, a in ARM.items():
            fs = [f"{H}/out/runs/heldout/{base}{nm}__{fn(a)}__s{s}.json" for s in seeds]
            if all(os.path.exists(f) for f in fs): J = [json.load(open(f)) for f in fs]; R[k] = (np.array([100 * j["auc"] for j in J]), 100 * sum(j["sys"]["late"] for j in J) / sum(j["sys"]["attempts"] for j in J))
        if len(R) < 3: print(f"   load x{sc}: incomplete ({sorted(R)})"); continue
        o = dict(miss={k: float(v[1]) for k, v in R.items()}, taa={k: float(v[0].mean()) for k, v in R.items()})
        for a, b in (("measured", "bench20"), ("bench20", "nominal"), ("measured", "nominal")): m, lo, hi, sd, n, p = ci(R[a][0] - R[b][0]); o[f"{a}-{b}"] = dict(mean=float(m), lo=float(lo), hi=float(hi), n=int(n), p=float(p))
        OUT[f"{lab}|{sc}"] = o; done.append(sc)
        print(f"   load x{sc}: misses nominal {o['miss']['nominal']:5.1f}% benchmark+20% {o['miss']['bench20']:5.1f}% measured {o['miss']['measured']:5.1f}% | TAA {o['taa']['nominal']:.2f} {o['taa']['bench20']:.2f} {o['taa']['measured']:.2f} | measured - benchmark {fmt(R['measured'][0] - R['bench20'][0])} | benchmark - nominal {fmt(R['bench20'][0] - R['nominal'][0])} | measured - nominal {fmt(R['measured'][0] - R['nominal'][0])}")
    for c in ("measured-bench20", "bench20-nominal", "measured-nominal"):
        if done:
            adj = holm([OUT[f"{lab}|{sc}"][c]["p"] for sc in done])
            for sc, a in zip(done, adj): OUT[f"{lab}|{sc}"][c]["holm_p"] = float(a)
    if done: print("   Holm p (measured - benchmark):", {sc: round(OUT[f'{lab}|{sc}']['measured-bench20']['holm_p'], 4) for sc in done})
json.dump(OUT, open(f"{H}/out/dose_summary.json", "w"), indent=1)
