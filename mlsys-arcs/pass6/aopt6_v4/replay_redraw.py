"""POST HOC variance study: replays the physical episodes of passes 3, 4 and 5 again with the frozen code, cost tables, calibrations and schedules of
each pass, changing only the seed of the clients' local mini-batch draws ('redraw'). Usage: replay_redraw.py <3|4|5> <rep-from> <rep-to>"""
import sys, os, json
H6 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = f"{H6}/out/redraw_phys"; os.makedirs(O, exist_ok=True); ps = sys.argv[1]; fn = lambda a: a.replace("+", "-").replace(":", "_").replace("@", "_at_")
if ps == "3":
    sys.path.insert(0, os.path.expanduser("~/mlsys-arcs/pass3/aopt3")); import phys_run as P; arms = lambda X: X["controllers"]; reg = lambda X: X["data_regime"]
    def build(seed, tab, X, arm): env = P.make_env(seed, tab, reg(X)); return env, P.controller(arm)
elif ps == "4":
    sys.path.insert(0, os.path.expanduser("~/mlsys-arcs/pass4/aopt4")); import phys4 as P; arms = lambda X: X["arms"]; reg = lambda X: X["regime"]
    def build(seed, tab, X, arm): env = P.make_env(seed, tab, reg(X)); return env, P.controller(arm)
else:
    sys.path.insert(0, os.path.expanduser("~/mlsys-arcs/pass5/aopt5")); import phys5 as P; arms = lambda X: X["arms"]; reg = lambda X: X["regime"]
    def build(seed, tab, X, arm): ctl, extra = P.C.make(arm); env = P.make_env(seed, tab, reg(X), extra); return env, ctl
W = P.W; tab = P.phys_table()
for rep in range(int(sys.argv[2]), int(sys.argv[3]) + 1):
    for exp, X in P.M["experiments"].items():
        for ep, seed in enumerate(X["episode_seeds"]):
            for arm in arms(X):
                out = f"{O}/p{ps}_{exp}_{fn(arm)}_ep{ep}_r{rep}.json"
                if os.path.exists(out): continue
                env, ctl = build(seed, tab, X, arm); sched = P.schedule(seed); P.patch_traces(env, sched); ctl.reset(None); env.seed = env.seed + 100000 * rep
                while not env.done: obs = env.observe(); act, _ = W.check(obs, ctl.act(obs)); env.step(act)
                s = env.summary(); json.dump(dict(auc=s["auc"], failures=s["failures"], successes=s["successes"], rounds=s["rounds"], rep=rep, ep=ep), open(out, "w"))
print("redraw", ps, sys.argv[2], sys.argv[3], flush=True)
