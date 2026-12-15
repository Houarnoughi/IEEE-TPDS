"""POST HOC failure-injection check for the pass-4 label-skew disagreement (2026-11-25).
For each of the 16 pass-4 skew episodes and each arm (learned3 = pass-3 signal, proxy = naive), the replay is FORCED to execute the schedule the
devices actually ran: the same clients and profiles in every round, the same uploads failing, the same completion times (hence the same round
times and byte accounting). Only the training itself is simulated, with replay mini-batches (redraw index r = 0..3). If the forced replay gives the
device TAA, the simulation of learning is faithful and the device-versus-replay gap comes from the schedule that arose (selections and failures);
if it does not, the gap lies in the training trajectory itself. Usage: diag_inject.py <gpu> <r0> <r1>"""
import sys, os, json
H6 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = f"{H6}/out/diag_inject"; os.makedirs(O, exist_ok=True)
sys.path.insert(0, os.path.expanduser("~/mlsys-arcs/pass4/aopt4")); import phys4 as P
W = P.W; tab = P.phys_table(); X = P.M["experiments"]["skew"]; P4 = os.path.expanduser("~/mlsys-arcs/pass4/out/phys"); dev = f"cuda:{sys.argv[1]}"
for rep in range(int(sys.argv[2]), int(sys.argv[3]) + 1):
    for ep, seed in enumerate(X["episode_seeds"]):
        for arm in ("learned3", "proxy"):
            out = f"{O}/forced_skew_{arm}_ep{ep}_r{rep}.json"
            if os.path.exists(out): continue
            D = json.load(open(f"{P4}/physical_skew_{arm}_ep{ep}.json")); env = P.make_env(seed, tab, X["regime"]); P.patch_traces(env, P.schedule(seed)); env.seed = env.seed + 100000 * rep; dl = env.cfg["deadline_s"]; n = 0
            for L in D["log"]:
                if env.done: break
                ok = {tuple(x) for x in L["success"]}; comp = L.get("completions", {}); act = [(int(i), p) for i, p in L["selected"]]
                env.completion = (lambda ok, comp: (lambda i, p, t=None: float(comp.get(str(i)) or 0.5 * dl) if (i, p) in ok else 2.0 * dl))(ok, comp)
                if not act: env.elapsed += L["dt"]; env.t += 1; env.curve.append((env.elapsed, env.bytes, env.curve[-1][2])); continue
                env.step(act); n += 1
            s = env.summary(); json.dump(dict(auc=s["auc"], failures=s["failures"], successes=s["successes"], rounds=s["rounds"], device_auc=D["auc"], device_failures=D["failures"], device_rounds=D["rounds"], forced_rounds=n, rep=rep, ep=ep), open(out, "w"))
print("inject", sys.argv[2], sys.argv[3], flush=True)
