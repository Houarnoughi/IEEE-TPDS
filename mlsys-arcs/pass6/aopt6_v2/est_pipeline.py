"""POST HOC estimator study: tuning on development seeds only, freeze, then held-out commands.
  est_pipeline.py stage2cmds      picks the online estimators' options from stage 1 and writes logs/est_stage2.cmds (margin sweep, CNN dev)
  est_pipeline.py freeze cnn      picks each estimator's margin on the CNN development runs, writes manifests/EST_v1_cnn.json (+ .sha256) and logs/est_heldout_cnn.cmds
  est_pipeline.py resnetdev       writes logs/est_dev_resnet.cmds (margin sweep on 3 development seeds, load 1, options from the CNN)
  est_pipeline.py freeze resnet   same as 'freeze cnn' for ResNet-18"""
import sys, os, json, glob, hashlib, datetime, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); P = __import__("os").path.expanduser("~/") + "research/arcs-opt/.venv/bin/python"; fn = lambda s: s.replace("+", "-").replace(":", "_").replace("@", "_at_").replace(",", "_")
KINDS = ("nom", "bench", "prof", "meas", "ewma", "pewma", "pp90"); MARG = (0, 5, 10, 20, 30, 50)
def taa(split, reg, arm, seeds):
    v = [f"{H}/out/runs/{split}/{reg}__{fn(arm)}__s{s}.json" for s in seeds]; return np.mean([100 * json.load(open(f))["auc"] for f in v]) if all(os.path.exists(f) for f in v) else None
def choice():
    out = {}
    for kind, hs in (("ewma", ["a0.3", "a0.7"]), ("pewma", ["a0.3", "a0.7"]), ("pp90", ["q0.75", "q0.9"])):
        best = None
        for h in hs:
            for f in ("", ":f5"):
                x = [taa("dev", "ordinary", f"est:{kind}:{m}:{h}{f}", range(600, 606)) for m in (5, 20)]
                assert all(v is not None for v in x), (kind, h, f); sc = float(np.mean(x))
                if best is None or sc > best[0]: best = (sc, h + f)
        out[kind] = dict(options=best[1], dev_taa=best[0])
    json.dump(out, open(f"{H}/out/est_choice.json", "w"), indent=1); return out
arm = lambda kind, m, ch: f"est:{kind}:{m}" + (":" + ch[kind]["options"] if kind in ch else "")
cmd = sys.argv[1]
if cmd == "stage2cmds":
    ch = choice(); print(ch); L = [f"{P} aopt6/run6.py arms dev {reg} {{G}} 600 605 {arm(k, m, ch)}" for reg in ("ordinary", "ordinary_L0", "ordinary_L20") for k in KINDS for m in MARG]; open(f"{H}/logs/est_stage2.cmds", "w").write("\n".join(L) + "\n"); print(len(L), "commands")
elif cmd == "resnetdev":
    ch = json.load(open(f"{H}/out/est_choice.json")); L = [f"{P} aopt6/run6.py arms dev cifarp_ordinary {{G}} 501 503 {arm(k, m, ch)}" for k in KINDS for m in MARG]; open(f"{H}/logs/est_dev_resnet.cmds", "w").write("\n".join(L) + "\n"); print(len(L), "commands")
elif cmd == "freeze":
    wl = sys.argv[2]; ch = json.load(open(f"{H}/out/est_choice.json")); regs, seeds, hreg, hs = (("ordinary_L0", "ordinary", "ordinary_L20"), range(600, 606), ("ordinary_L0", "ordinary", "ordinary_L20"), (9800, 9810)) if wl == "cnn" else (("cifarp_ordinary",), range(501, 504), ("cifarp_ordinary", "cifarp_ordinary_L0", "cifarp_ordinary_L20"), (10200, 10210))
    tab = {}; tuned = {}
    for k in KINDS:
        tab[k] = {}
        for m in MARG:
            x = [taa("dev", r, arm(k, m, ch), seeds) for r in regs]; assert all(v is not None for v in x), (k, m); tab[k][m] = dict(per_load=[float(v) for v in x], mean=float(np.mean(x)))
        tuned[k] = max(MARG, key=lambda m: tab[k][m]["mean"]); print(f"{wl} {k:6s} dev TAA by margin: " + " ".join(f"{m}%: {tab[k][m]['mean']:.2f}" for m in MARG) + f" -> tuned margin {tuned[k]}%")
    M = dict(id=f"EST_v1_{wl}", frozen_at=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), post_hoc=True, what="estimator study requested by the user on 2026-11-25: every estimator gets the deadline margin that maximises mean TAA on development seeds; frozen here before any held-out run of these arms",
             development=dict(seeds=list(seeds), regimes=list(regs), margins=list(MARG), online_options=ch, online_options_tuned_on="CNN, regime ordinary, development seeds 600-605, margins 5 and 20" , table=tab), tuned_margin=tuned,
             heldout=dict(regimes=list(hreg), pairs=[hs[0], hs[1] + 9], arms="per estimator: fixed 5% margin and tuned margin; measured-estimator observation variants at the tuned margin: lag1, noise0.1, noise0.2, noise0.4, @mid", contrasts="each estimator against the best online baseline (chosen on development TAA) and against the measured estimator; paired 95% t intervals over 20 pairs, Holm over the estimators per load level",
                          deviation_resnet="ResNet-18: margins tuned at load 1 only on 3 development seeds; online options taken from the CNN; loads 0 and 2 on held-out only for the tuned margins (compute)" if wl == "resnet" else None),
             code_sha256={f: hashlib.sha256(open(f"{H}/{f}", "rb").read()).hexdigest() for f in ("aopt6/estimators6.py", "aopt6/controllers6.py", "aopt6/world6.py", "aopt6/run6.py")})
    json.dump(M, open(f"{H}/manifests/EST_v1_{wl}.json", "w"), indent=1); s = hashlib.sha256(open(f"{H}/manifests/EST_v1_{wl}.json", "rb").read()).hexdigest(); open(f"{H}/manifests/EST_v1_{wl}.sha256", "w").write(s + f"  manifests/EST_v1_{wl}.json\n"); print("frozen", s)
    L = []
    for r in hreg:
        arms = []
        for k in KINDS:
            if wl == "cnn" or r == "cifarp_ordinary": arms.append(arm(k, 5, ch))
            arms.append(arm(k, tuned[k], ch))
        if not r.endswith("_L0"): arms += [f"est:meas:{tuned['meas']}:lag1", f"est:meas:{tuned['meas']}:noise0.1", f"est:meas:{tuned['meas']}:noise0.2", f"est:meas:{tuned['meas']}:noise0.4", f"est:meas:{tuned['meas']}@mid"] + [arm(k, tuned[k], ch) + "@mid" for k in ("ewma", "pewma", "pp90")]
        for a in dict.fromkeys(arms):
            for lo in hs: L.append(f"{P} aopt6/run6.py arms heldout {r} {{G}} {lo} {lo + 9} {a}")
    open(f"{H}/logs/est_heldout_{wl}.cmds", "w").write("\n".join(L) + "\n"); print(len(L), "held-out commands")
