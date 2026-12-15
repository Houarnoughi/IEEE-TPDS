"""POST HOC diagnosis of the pass-4 label-skew disagreement (physical -2.24 pp vs replay -0.15 pp for the pass-3 signal minus the proxy, 16 episodes).
Replays the 16 pass-4 skew episodes R times per arm with the frozen pass-4 code, cost table, calibration and shaping schedules, changing only the
seed of the clients' local mini-batch draws (the partition, model initialisation and schedule stay fixed). This gives the spread that replay itself has
for the 16-episode mean contrast when the local SGD noise is resampled, which is what a physical run does. Usage: diag_skew.py <gpu> <rep-from> <rep-to>"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.expanduser("~/mlsys-arcs/pass4/aopt4")); import phys4 as P4
H6 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = f"{H6}/out/diag_skew"; os.makedirs(O, exist_ok=True); W = P4.W; X = P4.M["experiments"]["skew"]; tab = P4.phys_table()
for rep in range(int(sys.argv[2]), int(sys.argv[3]) + 1):
    for ep, seed in enumerate(X["episode_seeds"]):
        for arm in ("learned3", "proxy", "lcval+div"):
            out = f"{O}/replay_skew_{arm.replace('+', '-')}_ep{ep}_r{rep}.json"
            if os.path.exists(out): continue
            env = W.Env(P4.base_cfg("skew"), seed, seed, "heldout", f"cuda:{sys.argv[1]}"); env.tab = tab["cnn"]; sched = P4.schedule(seed); P4.patch_traces(env, sched); ctl = P4.controller(arm); ctl.reset(None); env.seed = seed + 100000 * rep
            while not env.done: obs = env.observe(); act, _ = W.check(obs, ctl.act(obs)); env.step(act)
            s = env.summary(); json.dump(dict(auc=s["auc"], final_acc=s["final_acc"], failures=s["failures"], successes=s["successes"], rounds=s["rounds"], rep=rep, ep=ep), open(out, "w"))
print("diag_skew", sys.argv[2], sys.argv[3], flush=True)
