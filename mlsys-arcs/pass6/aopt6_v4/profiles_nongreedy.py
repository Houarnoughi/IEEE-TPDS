"""POST HOC check: how often do the arms that do not rank by value per byte choose the larger upload profiles, and what do those rounds bring?
Pass-2 environment, held-out pairs 9200-9209, frozen controllers. Per round: profiles of the selected jobs, accuracy before and after, round time.
Usage (pass-2 venv): profiles_nongreedy.py <regime> <gpu> <arms>"""
import sys, os, json
sys.argv_keep = sys.argv; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run6a as R
W = R.W; reg, dev, arms = sys.argv[1], f"cuda:{sys.argv[2]}", sys.argv[3].split(","); O = f"{R.H6}/out/profiles_nongreedy" + (f"_q{R.Q4}" if R.Q4 else ""); os.makedirs(O, exist_ok=True); S0, S1 = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (9200, 9209)
for s in range(S0, S1 + 1):
    for name in arms:
        out = f"{O}/{reg}__{name}__s{s}.json"
        if os.path.exists(out): continue
        env = W.Env(R.REG[reg], s, s, "heldout", dev); ctl = R.make(name, s, env); ctl.reset(env.observe()); L = []
        while not env.done:
            obs = env.observe(); act, rep = W.check(obs, ctl.act(obs)); a0 = env.curve[-1][2]; rec = env.step(act)
            L.append(dict(profiles=[p for _, p in act], ok=[p for _, p in rec["success"]], acc0=float(a0), acc1=float(rec["acc"]), dt=float(rec["dt"]), bytes=float(rec["bytes"])))
        json.dump(dict(auc=env.summary()["auc"], rounds=L, seed=s, arm=name, regime=reg), open(out, "w")); print(reg, name, s, flush=True)
