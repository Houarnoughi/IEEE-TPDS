"""Matched counterfactual for the token (session-budget) coupling, development seeds only. Two copies of the same episode are run with
greedy_measured up to round r; at round r copy A executes the scheduler's action, copy B executes the same action minus one selected client
(everything else identical, same traces). We then record, for that client, its tokens and whether it is feasible/selected in later rounds."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from aopt import world as W, controllers as C
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); M = json.load(open(f"{H}/manifests/ARCSOPT_PASS1_v1.json")); cfg = M["track_a"]["cfg_coupled"]; rows = []
for seed in (100, 101, 102, 103, 104):
    for r0 in (4, 9, 14):
        envs = [W.Env(cfg, seed, seed, "dev", "cuda:0") for _ in range(2)]; ctl = [C.Greedy(), C.Greedy()]; target = None; later = [dict(tokens=[], feasible=[], selected=[]) for _ in range(2)]
        for t in range(r0 + 8):
            for j, env in enumerate(envs):
                if env.done: continue
                obs = env.observe(); act, _ = W.check(obs, ctl[j].act(obs))
                if t == r0:
                    if j == 0: target = act[0][0] if act else None
                    else: act = [a for a in act if a[0] != target]
                if t > r0 and target is not None:
                    later[j]["tokens"].append(int(obs["tokens"][target])); later[j]["feasible"].append(bool(obs["avail"][target] and obs["tokens"][target] > 0)); later[j]["selected"].append(any(a[0] == target for a in act))
                env.step(act)
        if target is None: continue
        rows.append(dict(seed=seed, round=r0, client=int(target), used_now=later[0], held_back=later[1], next_round_feasible=(later[0]["feasible"][0], later[1]["feasible"][0]),
                         rounds_feasible_next5=(sum(later[0]["feasible"][:5]), sum(later[1]["feasible"][:5])), later_selected=(sum(later[0]["selected"][:5]), sum(later[1]["selected"][:5]))))
json.dump(rows, open(f"{H}/out/counterfactual_tokens.json", "w"), indent=1)
a = np.array([r["rounds_feasible_next5"] for r in rows]); t1 = np.array([(r["used_now"]["tokens"][0], r["held_back"]["tokens"][0]) for r in rows]); s = np.array([r["later_selected"] for r in rows])
print(f"{len(rows)} matched pairs: tokens of the client at the next round, used now {t1[:,0].mean():.2f} vs held back {t1[:,1].mean():.2f}; rounds feasible in the next 5: {a[:,0].mean():.2f} vs {a[:,1].mean():.2f}; "
      f"pairs where holding back gives strictly more feasible rounds: {(a[:,1] > a[:,0]).sum()}/{len(rows)}; times selected in the next 5 rounds: {s[:,0].mean():.2f} vs {s[:,1].mean():.2f}")
