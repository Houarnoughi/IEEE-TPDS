import sys, os, math, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aopt import codec, world as W, controllers as C
DEV = "cpu"; SMALL = dict(max_rounds=6, time_budget_s=40.0, eval_n=2000)

def test_codec_roundtrip_matches_real_decode_and_sizes():
    g = torch.Generator().manual_seed(0); u = {k: torch.randn(s, generator=g) * 0.01 for k, s in W.SHAPES.items()}
    for p in codec.PROFILES:
        f = codec.encode(u, p); head, d = codec.decode(f); assert all(torch.equal(d[k], codec.roundtrip(u[k], p)) for k in u), p
        n = sum(int(np.prod(s)) for s in W.SHAPES.values()); assert head["body_bytes"] == {"FP32": 4 * n, "INT8": n, "INT4": sum((int(np.prod(s)) + 1) // 2 for s in W.SHAPES.values())}[p]
    assert torch.equal(codec.decode(codec.encode(u, "FP32"))[1]["w1"], u["w1"])
    bad = bytearray(codec.encode(u, "INT8")); bad[-1] ^= 1
    try: codec.decode(bytes(bad)); assert False
    except ValueError: pass

def test_feasibility_checker_and_repairs():
    env = W.Env(dict(SMALL, tokens=True), 1, 1, device=DEV); obs = env.observe(); obs["avail"][:] = True; obs["avail"][3] = False; obs["tokens"][4] = 0
    act, rep = W.check(obs, [(0, "FP32"), (0, "INT8"), (3, "INT8"), (4, "INT8"), (1, "FP32"), (2, "FP32"), (5, "FP32"), (6, "INT4"), (7, "INT4"), (8, "INT4"), (9, "INT4"), (10, "INT4"), (11, "XX")])
    kinds = [r[0] for r in rep]; assert act[:3] == [(0, "FP32"), (1, "FP32"), (2, "FP32")] and "duplicate" in kinds and "unavailable" in kinds and "no_token" in kinds and "over_bytes" in kinds and "invalid" in kinds
    assert len(act) <= obs["cfg"]["K"] and sum(obs["table"]["frame_bytes"][p] for _, p in act) <= obs["cfg"]["round_bytes"]

def test_accounting_concurrent_time_failed_bytes_and_no_contributor():
    env = W.Env(SMALL, 1, 1, device=DEV); tab = env.tab; t = env.t
    env.tr["bw"][t, :] = 100.0; env.tr["bw"][t, 1] = 0.5                                 # client 1 cannot finish FP32 in time
    T0 = env.completion(0, "FP32"); T1 = env.completion(1, "FP32"); assert T0 < 5 < T1
    rec = env.step([(0, "FP32"), (1, "FP32")]); assert rec["success"] == [(0, "FP32")] and rec["failed"] == [(1, "FP32")]
    assert abs(rec["dt"] - (5.0 + tab["server_accept_s"])) < 1e-9                         # slowest client hits the deadline; not a sum of client times
    tx0 = T1 - 1.044 * 8 * tab["frame_bytes"]["FP32"] / 0.5e6; exp_b = tab["frame_bytes"]["FP32"] * (1 + (5.0 - tx0) / (T1 - tx0)); assert abs(rec["bytes"] - exp_b) < 1.0
    a0 = env.curve[-1][2]; P0 = {k: v.clone() for k, v in env.P.items()}; rec = env.step([]); assert rec["no_contributor"] and rec["dt"] == 1.0 and all(torch.equal(P0[k], env.P[k]) for k in P0) and env.curve[-1][2] == a0
    env.tr["bw"][env.t, :] = 0.01; rec = env.step([(2, "FP32")]); assert rec["no_contributor"] and rec["dt"] == 5.0 and all(torch.equal(P0[k], env.P[k]) for k in P0)

def test_tokens_change_future_feasible_set():
    env = W.Env(dict(SMALL, tokens=True, token_cap=1, token_regen=5), 1, 1, device=DEV); env.tr["avail"][:] = True; env.step([(0, "INT8")]); obs = env.observe(); assert obs["tokens"][0] == 0 and obs["tokens"][1] == 1
    act, rep = W.check(obs, [(0, "INT8")]); assert act == [] and rep[0][0] == "no_token"

def test_deterministic_replay_and_identical_traces_across_controllers():
    a = W.run_episode(C.Greedy(), SMALL, 3, 7, device=DEV, keep_log=True); b = W.run_episode(C.Greedy(), SMALL, 3, 7, device=DEV, keep_log=True); assert a["curve"] == b["curve"] and a["log"] == b["log"]
    e1, e2 = W.Env(SMALL, 3, 7, device=DEV), W.Env(SMALL, 9, 7, device=DEV); assert np.array_equal(e1.tr["bw"], e2.tr["bw"]) and np.array_equal(e1.tr["avail"], e2.tr["avail"])
    c = W.run_episode(C.StaticTier(), SMALL, 3, 7, device=DEV, keep_log=True); assert c["log"] != a["log"]              # outcomes depend on the chosen clients/profiles

def test_solver_matches_exhaustive_enumeration_and_greedy_is_not_better():
    rng = np.random.default_rng(0); tab = W.cost_table(); fb = tab["frame_bytes"]; worse = 0
    for trial in range(40):
        n = 7; V = {(i, p): float(rng.uniform(-0.2, 1.0)) for i in range(n) for p in W.PROF}; V = {k: v for k, v in V.items() if v > 0}; K = 3; cap = float(rng.uniform(1.0e6, 2.5e6))
        bv, bs = C.brute_force(V, fb, K, cap); sel, info = C.solve_assignment(V, fb, K, cap, 2.0); assert info["status"] == "OPTIMAL" and abs(info["objective"] - bv) < 1e-3, (trial, info, bv)
        used = set(); b = 0.0; gv = 0.0; cnt = 0
        for k, v in sorted(V.items(), key=lambda kv: -kv[1] / fb[kv[0][1]]):
            if k[0] in used or cnt >= K or b + fb[k[1]] > cap: continue
            used.add(k[0]); b += fb[k[1]]; gv += v; cnt += 1
        assert gv <= bv + 1e-9; worse += gv < bv - 1e-6
    assert worse > 0

def test_same_aggregation_for_all_controllers():
    env = W.Env(SMALL, 2, 2, device=DEV); env.tr["bw"][0, :] = 100.0; P0 = {k: v.clone() for k, v in env.P.items()}; upd, _ = env._train([0, 1]); w = env.n[[0, 1]] / env.n[[0, 1]].sum()
    exp = {k: P0[k] + sum(float(w[j]) * codec.roundtrip(upd[k][j], p) for j, p in enumerate(("FP32", "INT4"))) for k in P0}; env.step([(0, "FP32"), (1, "INT4")]); assert all(torch.allclose(env.P[k], exp[k], atol=1e-6) for k in exp)

def test_all_online_controllers_run_through_the_common_evaluator():
    for ctl in (C.StaticTier(), C.RandomFeasible(1), C.Greedy(estimates="simple"), C.Greedy(), C.CPSAT(), C.Planner(horizon=3)):
        s = W.run_episode(ctl, dict(SMALL, tokens=True), 1, 1, device=DEV); assert s["rounds"] > 0 and 0 <= s["auc"] <= 1 and s["bytes"] <= 25e6 + 1
