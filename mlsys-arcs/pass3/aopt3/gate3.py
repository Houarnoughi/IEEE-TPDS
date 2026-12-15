import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world3 as W, controllers3 as C
from math import sqrt
G = json.load(open(f"{W.HERE}/manifests/GATES_v1.json"))["planning_rl_gate"]; cfg = G["regime"]; dev = sys.argv[1]; sig = "learned"; SEEDS = range(100, 110); R = {}
def ep(mk, s):
    env = W.Env(cfg, s, s, "dev", dev); ctl = mk(env); ctl.reset(None)
    while not env.done:
        obs = env.observe(); act, rep = W.check(obs, ctl.act(obs)); env.step(act)
    return env.summary()
for nm, mk in (("greedy_proxy", lambda e: C.Greedy("proxy")), ("greedy_learned", lambda e: C.Greedy(sig)), ("cpsat_learned", lambda e: C.CPSAT(sig)), ("planner_H6_learned", lambda e: C.Planner(sig, horizon=6)), ("oracle_planner_H6_learned", lambda e: C.Planner(sig, horizon=6, oracle_env=e))):
    rs = [ep(mk, s) for s in SEEDS]; R[nm] = [r["auc"] for r in rs]; print(f"{nm:28s} AUC {100*np.mean(R[nm]):.2f} succ {np.mean([r['successes'] for r in rs]):.0f} fail {np.mean([r['failures'] for r in rs]):.1f} bad-share {np.mean([r['bad_share_of_successes'] for r in rs]):.2f}", flush=True)
out = dict(auc=R, contrasts={})
for a in ("planner_H6_learned", "oracle_planner_H6_learned"):
    d = 100 * (np.array(R[a]) - np.array(R["cpsat_learned"])); hw = 2.262 * d.std(ddof=1) / sqrt(10); out["contrasts"][a] = dict(mean=float(d.mean()), lo=float(d.mean() - hw), hi=float(d.mean() + hw), pos=int((d > 0).sum())); print(f"  {a} - cpsat_learned: {d.mean():+.2f} pp [{d.mean()-hw:+.2f}, {d.mean()+hw:+.2f}] pos {(d>0).sum()}/10")
out["passes"] = any(v["mean"] >= 0.5 and v["lo"] > 0 for v in out["contrasts"].values()); json.dump(out, open(f"{W.HERE}/out/gate3.json", "w"), indent=1); print("gate passes:", out["passes"])
