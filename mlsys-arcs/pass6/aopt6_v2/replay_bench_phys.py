"""POST HOC idle-device split: replays the physical COST episodes of passes 3, 4 and 5 (small models, no injected load) with the frozen code,
cost tables, calibrations and schedules of each pass, for three estimators: nominal, benchmark-scaled + 20% margin, measured.
Usage: replay_bench_phys.py <3|4|5>"""
import sys, os, json
H6 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = f"{H6}/out/idle_split"; os.makedirs(O, exist_ok=True); ps = sys.argv[1]
if ps == "3": sys.path.insert(0, os.path.expanduser("~/mlsys-arcs/pass3/aopt3")); import phys_run as P; exp = "cost"; G = lambda est: P.C.Greedy("proxy", estimates=est); reg = lambda X: X["data_regime"]; mk = lambda seed, tab, X: P.make_env(seed, tab, reg(X))
elif ps == "4": sys.path.insert(0, os.path.expanduser("~/mlsys-arcs/pass4/aopt4")); import phys4 as P; exp = "cost"; G = lambda est: P.C.Greedy("proxy", estimates=est); mk = lambda seed, tab, X: P.make_env(seed, tab, X["regime"])
else: sys.path.insert(0, os.path.expanduser("~/mlsys-arcs/pass5/aopt5")); import phys5 as P; exp = "fem_cost"; G = lambda est: P.C.Greedy("proxy", estimates=est); mk = lambda seed, tab, X: P.make_env(seed, tab, X["regime"], {})
sys.path.insert(0, f"{H6}/aopt6"); import controllers6 as C6          # installs the benchmark-scaled estimator into the shared p_success
W = P.W; tab = P.phys_table(); X = P.M["experiments"][exp]
for ep, seed in enumerate(X["episode_seeds"]):
    for nm, est in (("measured", "measured"), ("nominal", "simple"), ("bench20", "bench20"), ("prof20", "prof20")):
        out = f"{O}/p{ps}_{exp}_{nm}_ep{ep}.json"
        if os.path.exists(out): continue
        env = mk(seed, tab, X); ctl = G(est); P.patch_traces(env, P.schedule(seed)); ctl.reset(None); att = late = 0
        while not env.done:
            obs = env.observe(); act, _ = W.check(obs, ctl.act(obs)); rec = env.step(act); att += len(act); late += len(rec["failed"])
        s = env.summary(); json.dump(dict(auc=s["auc"], attempts=att, late=late, rounds=s["rounds"], ep=ep, arm=nm), open(out, "w")); print(ps, exp, nm, ep, "TAA %.4f late %d/%d" % (s["auc"], late, att), flush=True)
