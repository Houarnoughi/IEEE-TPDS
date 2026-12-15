"""POST HOC speed-filter / duration-penalty arms: pick the threshold and the penalty exponent on development seeds, freeze, write held-out commands.
Usage: est_pipeline2.py <cnn|resnet>"""
import sys, os, json, hashlib, datetime, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); P = __import__("os").path.expanduser("~/") + "research/arcs-opt/.venv/bin/python"; fn = lambda s: s.replace("+", "-").replace(":", "_").replace("@", "_at_").replace(",", "_"); wl = sys.argv[1]
regs, seeds, hreg, hs = (("ordinary_L0", "ordinary", "ordinary_L20"), range(600, 606), ("ordinary_L0", "ordinary", "ordinary_L20"), (9800, 9810)) if wl == "cnn" else (("cifarp_ordinary",), range(501, 504), ("cifarp_ordinary",), (10200, 10210))
def taa(reg, arm):
    v = [f"{H}/out/runs/dev/{reg}__{fn(arm)}__s{s}.json" for s in seeds]; return float(np.mean([100 * json.load(open(f))["auc"] for f in v])) if all(os.path.exists(f) for f in v) else None
FAM = {"bench_sf": [f"est:bench:5:sf{t}" for t in ("0.3", "0.4", "0.5", "0.6", "0.7", "0.8")], "meas_sf": [f"est:meas:5:sf{t}" for t in ("0.3", "0.4", "0.5", "0.6", "0.7", "0.8")], "meas_dp": [f"est:meas:5:dp{x}" for x in ("0.5", "1", "2", "4")], "bench_dp": [f"est:bench:5:dp{x}" for x in ("0.5", "1", "2", "4")]}
tab = {}; pick = {}
for fam, arms in FAM.items():
    tab[fam] = {}
    for a in arms:
        x = [taa(r, a) for r in regs]; assert all(v is not None for v in x), a; tab[fam][a] = dict(per_load=x, mean=float(np.mean(x)))
    pick[fam] = max(arms, key=lambda a: tab[fam][a]["mean"]); edge = pick[fam] in (arms[0], arms[-1]); print(f"{wl} {fam}: " + " ".join(f"{a.split(':')[-1]}: {tab[fam][a]['mean']:.2f}" for a in arms) + f" -> {pick[fam]}" + (" (GRID EDGE)" if edge else ""))
M = dict(id=f"EST_v2_{wl}", frozen_at=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), post_hoc=True, what="speed-filter and round-duration-penalty arms requested by the user on 2026-11-25; threshold / exponent chosen on development seeds, frozen before any held-out run of these arms", development=dict(seeds=list(seeds), regimes=list(regs), table=tab), chosen=pick, at_grid_edge={f: pick[f] in (FAM[f][0], FAM[f][-1]) for f in FAM}, note_equivalence="est:bench:5:sf<x> is the same rule as est:bench:<100(1-x)> (benchmark estimator with margin 1-x)", code_sha256={f: hashlib.sha256(open(f"{H}/{f}", "rb").read()).hexdigest() for f in ("aopt6/estimators6.py", "aopt6/controllers6.py", "aopt6/world6.py", "aopt6/run6.py")})
json.dump(M, open(f"{H}/manifests/EST_v2_{wl}.json", "w"), indent=1); s = hashlib.sha256(open(f"{H}/manifests/EST_v2_{wl}.json", "rb").read()).hexdigest(); open(f"{H}/manifests/EST_v2_{wl}.sha256", "w").write(s + f"  manifests/EST_v2_{wl}.json\n"); print("frozen", s)
L = [f"{P} aopt6/run6.py arms heldout {r} {{G}} {lo} {lo + 9} {a}" for r in hreg for a in pick.values() for lo in hs]; open(f"{H}/logs/est_v2_heldout_{wl}.cmds", "w").write("\n".join(L) + "\n"); print(len(L), "held-out commands")
