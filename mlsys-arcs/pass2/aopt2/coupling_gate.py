import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world2 as W, controllers2 as C
from math import sqrt
G = json.load(open(f"{W.HERE}/manifests/COUPLING_GATE_v1.json")); dev = sys.argv[2] if len(sys.argv) > 2 else "cuda:0"; name = sys.argv[1]; cfg = G["regimes"][name]; SEEDS = range(100, 110)
class Oracle(C.Planner):
    """Upper-bound probe: sees the true future availability and whether each (client, profile) would meet the deadline in each planned round."""
    def __init__(self, env, **kw): super().__init__(**kw); self.env = env; self.name = "oracle_planner_H%d" % self.H
    def act(self, obs):
        from ortools.sat.python import cp_model
        env = self.env; c = obs["cfg"]; fb = obs["table"]["frame_bytes"]; N = obs["N"]; V = {}; u = np.sqrt(obs["n"] / obs["n"].mean()) * obs["last_loss"] / np.log(10.0); q = {"FP32": 1.0, "INT8": self.w["q8"], "INT4": self.w["q4"]}
        for h in range(self.H):
            t = env.t + h
            for i in range(N):
                if not env.tr["avail"][t, i] or obs["cool"][i] > h: continue
                for p in W.PROF:
                    ok = env.completion(i, p, t) <= c["deadline_s"]; v = u[i] * q[p] * (1 + self.w["w_d"] * obs["age"][i] / 10.0) if ok else -self.w["w_r"]
                    if v > 0: V[(h, i, p)] = (self.g ** h) * v
        if not any(k[0] == 0 for k in V): return []
        m = cp_model.CpModel(); x = {k: m.NewBoolVar(str(k)) for k in V}; cap = int(obs["round_budget"])
        for h in range(self.H):
            ks = [k for k in x if k[0] == h]
            if ks: m.Add(sum(x[k] for k in ks) <= c["K"]); m.Add(sum(int(fb[k[2]]) * x[k] for k in ks) <= cap)
        for i in {k[1] for k in x}:
            ki = [k for k in x if k[1] == i]
            for h in range(self.H):
                kh = [k for k in ki if k[0] == h]
                if kh: m.Add(sum(x[k] for k in kh) <= 1)
                win = [k for k in ki if h <= k[0] <= h + c["cooldown"]]
                if len(win) > 1: m.Add(sum(x[k] for k in win) <= 1)
        m.Maximize(sum(int(round(C.SCALE * V[k])) * x[k] for k in x)); sel, info = C._solve(m, x, self.tl); self.info.append(info); return sorted([(i, p) for (h, i, p) in sel if h == 0], key=lambda k: -V[(0,) + k])
def episode(mk, s):
    env = W.Env(cfg, s, s, "dev", dev); ctl = mk(env); ctl.reset(env.observe())
    while not env.done:
        obs = env.observe(); act, rep = W.check(obs, ctl.act(obs)); env.step(act)
    return env.summary()
# 1. matched counterfactual
pairs = []
for s in SEEDS:
    for r0 in (5, 12, 20):
        envs = [W.Env(cfg, s, s, "dev", dev) for _ in range(2)]; ctl = [C.CPSAT(), C.CPSAT()]; [k.reset(None) for k in ctl]; target = None; feas = [[], []]
        for t in range(r0 + 6):
            for j, env in enumerate(envs):
                obs = env.observe(); act, _ = W.check(obs, ctl[j].act(obs))
                if t == r0:
                    if j == 0: target = act[0][0] if act else None
                    else: act = [a for a in act if a[0] != target]
                if t > r0 and target is not None: feas[j].append(W.feasible(obs, target))
                env.step(act)
        if target is not None: pairs.append((sum(feas[0][:5]), sum(feas[1][:5])))
pairs = np.array(pairs); share = float(np.mean(pairs[:, 0] != pairs[:, 1])); print(f"{name}: counterfactual pairs {len(pairs)}; feasible rounds in next 5: used now {pairs[:,0].mean():.2f} vs held back {pairs[:,1].mean():.2f}; share of pairs changed {share:.2f}", flush=True)
# 2. outcome materiality
R = {}
for nm, mk in (("greedy", lambda e: C.Greedy()), ("cpsat_1round", lambda e: C.CPSAT()), ("planner_H6", lambda e: C.Planner(horizon=6)), ("oracle_planner_H6", lambda e: Oracle(e, horizon=6))):
    rs = [episode(mk, s) for s in SEEDS]; R[nm] = rs; print(f"  {nm:18s} AUC {100*np.mean([r['auc'] for r in rs]):.2f} succ {np.mean([r['successes'] for r in rs]):.0f} fail {np.mean([r['failures'] for r in rs]):.1f} distinct {np.mean([r['distinct_clients'] for r in rs]):.1f} bytes {np.mean([r['bytes'] for r in rs])/1e6:.1f}", flush=True)
out = dict(regime=name, cfg=cfg, counterfactual=dict(pairs=len(pairs), share_changed=share, mean_feasible_used=float(pairs[:, 0].mean()), mean_feasible_held=float(pairs[:, 1].mean())), contrasts={})
for a in ("planner_H6", "oracle_planner_H6"):
    d = 100 * (np.array([r["auc"] for r in R[a]]) - np.array([r["auc"] for r in R["cpsat_1round"]])); hw = 2.262 * d.std(ddof=1) / sqrt(len(d)); out["contrasts"][a] = dict(mean=float(d.mean()), sd=float(d.std(ddof=1)), lo=float(d.mean() - hw), hi=float(d.mean() + hw), pos=int((d > 0).sum()))
    print(f"  {a} - cpsat_1round: {d.mean():+.2f} pp SD {d.std(ddof=1):.2f} 95% t [{d.mean()-hw:+.2f}, {d.mean()+hw:+.2f}] pos {(d>0).sum()}/10")
out["coupling_ok"] = share >= 0.5; out["material"] = any(v["mean"] >= 0.5 and v["lo"] > 0 for v in out["contrasts"].values()); out["qualifies"] = out["coupling_ok"] and out["material"]; out["auc"] = {k: [r["auc"] for r in v] for k, v in R.items()}
json.dump(out, open(f"{W.HERE}/out/coupling_gate_{name}.json", "w"), indent=1); print(f"  => coupling criterion {'met' if out['coupling_ok'] else 'NOT met'}; outcome materiality {'met' if out['material'] else 'NOT met'}")
