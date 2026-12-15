"""POST HOC diagnosis: where do the deadline misses of the held-out ResNet-18 replay come from? Reruns a few held-out pairs with per-job records.
Usage: diag_heldout_miss.py <gpu> <seed0> <seed1>"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world6 as W, controllers6 as C
REG = json.load(open(f"{W.HERE}/manifests/REGIMES_v1.json"))["regimes"]; W.use_cifar(); cfg = dict(REG["cifarp_ordinary"]); cfg.pop("target", None); dev = f"cuda:{sys.argv[1]}"; rows = []
for s in range(int(sys.argv[2]), int(sys.argv[3]) + 1):
    for arm in ("proxy@nominal", "proxy"):
        ctl, extra = C.make(arm, s); env = W.Env(dict(cfg, **extra), s, s, "heldout", dev); ctl.reset(env.observe())
        while not env.done:
            obs = env.observe(); act, _ = W.check(obs, ctl.act(obs)); t = env.t
            for i, p in act:
                T = env.tab["tiers"][env.tiers[i]]; fb = env.tab["frame_bytes"][p]; comp = float(env.completion(i, p)); up = T["link_ratio"] * 8.0 * fb / (env.tr["bw"][t, i] * 1e6)
                rows.append(dict(seed=s, arm=arm, round=int(t), tier=env.tiers[i], profile=p, completion=comp, late=bool(comp > env.cfg["deadline_s"]), load=float(env.tr["load"][t, i]), cnoise=float(env.tr["cnoise"][t, i]), bw=float(env.tr["bw"][t, i]), bw_median=float(env.cfg["bw_median"][env.tiers[i]]), train_part=float(comp - up), upload_part=float(up), k=len(act)))
            env.step(act)
        print(s, arm, "TAA %.4f" % env.summary()["auc"], flush=True)
tc = {t: int(sum(1 for x in env.tiers if x == t)) for t in set(env.tiers)}
json.dump(dict(rows=rows, tier_counts=tc, cfg={k: v for k, v in env.cfg.items() if isinstance(v, (int, float, str, dict))}), open(f"{W.HERE}/out/diag_heldout_miss.json", "w"), default=float)
