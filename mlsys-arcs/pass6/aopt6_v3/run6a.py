"""Pass-6 family A and the systems-metric reruns of the pass-2 scheduler layers, on the PASS-2 environment and code (imported read-only) and the
pass-2 held-out pairs 9200-9219. Instrumented loop: per-round predicted completion of every selected client, bytes, decision time.
The oracle planner is the pass-2 upper-bound probe (copied from pass2/aopt2/coupling_gate.py, where it is defined inside a script): it sees the
true future availability and deadline outcomes. PPO policies are the frozen pass-2 files out/rl/ppo_dutyA_{long,myopic}.zip (trained in duty_A).
Usage (pass2/.venv python): run6a.py <regime> <gpu> <seed-from> <seed-to> <arm,arm,...>
arms: static_tier random_feasible greedy_simple greedy_measured cpsat_1round planner_H6 oracle_planner_H6 ppo_long ppo_myopic"""
import sys, os, json, time, numpy as np
P2 = os.path.expanduser("~/mlsys-arcs/pass2"); sys.path.insert(0, f"{P2}/aopt2"); import world2 as W, controllers2 as C
H6 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REG = dict(json.load(open(f"{P2}/manifests/ARCSOPT_PASS2_v1.json"))["track_a"]["regimes"]); REG.update(json.load(open(f"{P2}/manifests/COUPLING_GATE_v1.json"))["regimes"])
class Oracle(C.Planner):
    def __init__(self, env, **kw): super().__init__(**kw); self.env = env; self.name = "oracle_planner_H%d" % self.H
    def act(self, obs):
        from ortools.sat.python import cp_model
        env = self.env; c = obs["cfg"]; fb = obs["table"]["frame_bytes"]; N = obs["N"]; V = {}; u = np.sqrt(obs["n"] / obs["n"].mean()) * obs["last_loss"] / np.log(10.0); q = {"FP32": 1.0, "INT8": self.w["q8"], "INT4": self.w["q4"]}; duty = c["regime"] == "duty"
        for h in range(self.H):
            t = env.t + h
            for i in range(N):
                if not env.tr["avail"][t, i] or obs["cool"][i] > h: continue
                for p in W.PROF:
                    ok = env.completion(i, p, t) <= c["deadline_s"]; v = u[i] * q[p] * (1 + self.w["w_d"] * obs["age"][i] / 10.0) if ok else -self.w["w_r"]
                    if v > 0: V[(h, i, p)] = (self.g ** h) * v
        if not any(k[0] == 0 for k in V): return []
        m = cp_model.CpModel(); x = {k: m.NewBoolVar(str(k)) for k in V}; cap = int(obs["round_budget"]); extra = []
        for h in range(self.H):
            ks = [k for k in x if k[0] == h]
            if ks: m.Add(sum(x[k] for k in ks) <= c["K"]); m.Add(sum(int(fb[k[2]]) * x[k] for k in ks) <= cap)
        for i in {k[1] for k in x}:
            ki = [k for k in x if k[1] == i]
            for h in range(self.H):
                kh = [k for k in ki if k[0] == h]
                if kh: m.Add(sum(x[k] for k in kh) <= 1)
                if duty:
                    win = [k for k in ki if h <= k[0] <= h + c["cooldown"]]
                    if len(win) > 1: m.Add(sum(x[k] for k in win) <= 1)
            if not duty:                         # ordinary regime: the same diminishing-returns discount for repeated use as the forecast planner
                uses = m.NewIntVar(0, self.H, f"u{i}"); m.Add(uses == sum(x[k] for k in ki)); vmax = max(V[k] for k in ki)
                for j in range(1, self.H):
                    z = m.NewBoolVar(f"z{i}_{j}"); m.Add(uses >= j + 1).OnlyEnforceIf(z); m.Add(uses <= j).OnlyEnforceIf(z.Not()); extra.append(-int(round(C.SCALE * vmax * (1 - self.rep) * (self.rep ** (j - 1)))) * z)
        m.Maximize(sum(int(round(C.SCALE * V[k])) * x[k] for k in x) + sum(extra)); sel, info = C._solve(m, x, self.tl); self.info.append(info); return sorted([(i, p) for (h, i, p) in sel if h == 0], key=lambda k: -V[(0,) + k])
_PPO = {}
Q4 = os.environ.get("ARCS_Q4")          # POST HOC: value discount of the smallest profile for every arm built here (default: the frozen 0.70)
if Q4: C.DEFAULT_W["q4"] = float(Q4)
MARGIN = os.environ.get("ARCS_MARGIN")          # POST HOC: deadline scaled by (1 - margin) for every measured-cost arm built here (default: the frozen 5% margin of pass 2)
if MARGIN: C.frozen_margin = lambda m=1.0 / (1.0 - float(MARGIN) / 100.0) - 1.0: m
def _tuned(method="qlognehvi"):
    """Weights of a tuner's finalist (optimizer seed 0, best TAA within the anchor's bytes) of pass 2; q4 overridden when ARCS_Q4 is set."""
    for r in json.load(open(f"{P2}/out/trackb/heldout_finalists.json"))["runs"]:
        if r["method"] == method and r["optimizer_seed"] == 0: w = dict(r["finalists"]["best_auc_within_anchor_bytes"]["weights"]); break
    if Q4: w["q4"] = float(Q4)
    return w
def make(name, seed, env):
    if name in ("tuned_bo", "tuned_nsga", "tuned_pso"): return C.Greedy(w=_tuned({"tuned_bo": "qlognehvi", "tuned_nsga": "nsga2_pymoo", "tuned_pso": "mopso"}[name]), name=name)
    if name.startswith("ppo_"):
        from stable_baselines3 import PPO
        import rl2 as R
        if name not in _PPO: _PPO[name] = PPO.load(f"{H6}/out/rl/ppo_dutyA_ent" if name == "ppo_ent" else f"{P2}/out/rl/ppo_dutyA_{name[4:]}", device="cpu")          # ppo_ent: post hoc policy of ppo_long6.py
        return R.RLController(_PPO[name], name=name)
    return {"static_tier": lambda: C.StaticTier(), "random_feasible": lambda: C.RandomFeasible(seed), "greedy_simple": lambda: C.Greedy(estimates="simple"), "greedy_measured": lambda: C.Greedy(), "cpsat_1round": lambda: C.CPSAT(),
            "planner_H6": lambda: C.Planner(horizon=6), "oracle_planner_H6": lambda: Oracle(env, horizon=6)}[name]()
def episode(name, cfg, s, dev, target=0.70, redraw=0):
    env = W.Env(cfg, s, s, "heldout", dev); ctl = make(name, s, env); ctl.reset(env.observe()); fb = env.tab["frame_bytes"]; L = []
    if redraw: env.seed = s + 100000 * redraw                       # post hoc variance study: other local mini-batch draws
    while not env.done:
        obs = env.observe(); t0 = time.perf_counter(); prop = ctl.act(obs); dms = 1e3 * (time.perf_counter() - t0); act, rep = W.check(obs, prop); comp = [float(env.completion(i, p)) for i, p in act]; rec = env.step(act); ok = sum(fb[p] for _, p in rec["success"])
        L.append(dict(dt=rec["dt"], n_sel=len(act), n_late=len(rec["failed"]), comp=comp, bytes_ok=ok, bytes_wasted=rec["bytes"] - ok, acc=rec["acc"], elapsed=env.elapsed, decision_ms=dms))
    A = [r for r in L if r["n_sel"] > 0]; comp = [v for r in A for v in r["comp"]]; dts = [r["dt"] for r in A]; att = sum(r["n_sel"] for r in A); late = sum(r["n_late"] for r in A); ok = sum(r["bytes_ok"] for r in A); wa = sum(r["bytes_wasted"] for r in A); dm = [r["decision_ms"] for r in A]; q = lambda a, p: float(np.quantile(a, p)) if len(a) else None
    ttt = next((r["elapsed"] for r in L if r["acc"] >= target), None); s_ = env.summary()
    sysm = dict(round_s_median=q(dts, 0.5), round_s_p95=q(dts, 0.95), client_completion_s_median=q(comp, 0.5), client_completion_s_p95=q(comp, 0.95), attempts=att, late=late, miss_rate=late / max(att, 1), bytes_ok=ok, bytes_wasted=wa, wasted_share=wa / max(ok + wa, 1), budget_use=(ok + wa) / env.cfg["byte_cap"], time_to_target_s=ttt, target=target,
                decision_ms_median=q(dm, 0.5), decision_ms_p95=q(dm, 0.95), decision_ms_max=max(dm) if dm else None, decision_share_of_round=(float(np.median(dm)) / 1e3 / float(np.median(dts))) if dm and dts else None, idle_rounds=len(L) - len(A))
    return dict(auc=s_["auc"], final_acc=s_["final_acc"], successes=s_["successes"], failures=s_["failures"], bytes=s_["bytes"], rounds=s_["rounds"], seed=s, sys=sysm, curve=[(round(float(a), 2), round(float(b), 4)) for a, _, b in env.curve])
if __name__ == "__main__":
    reg, dev, s0, s1, arms = sys.argv[1], f"cuda:{sys.argv[2]}", int(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split(","); RD = int(sys.argv[6]) if len(sys.argv) > 6 else 0; O = f"{H6}/out/runs/" + (os.environ.get("ARCS_RUNDIR") or "heldoutA") + (f"_redraw{RD}" if RD else "") + (f"_m{MARGIN}" if MARGIN else ""); os.makedirs(O, exist_ok=True)
    for s in range(s0, s1 + 1):
        for arm in arms:
            out = f"{O}/{reg}__{arm}__s{s}.json"
            if not os.path.exists(out): json.dump(episode(arm, REG[reg], s, dev, redraw=RD), open(out, "w"), default=float)
    print("A", reg, s0, s1, sys.argv[5], flush=True)
