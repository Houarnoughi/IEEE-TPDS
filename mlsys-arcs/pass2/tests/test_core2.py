import sys, os, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "aopt2"))
import world2 as W, controllers2 as C, codec
DEV = "cpu"; SMALL = dict(max_rounds=6, time_budget_s=60.0, eval_n=2000)

def test_batched_cnn_equals_per_client_reference_and_update_shapes_match_profiled_model():
    import torch.nn as nn
    torch.manual_seed(0); S = 3; P = {k: torch.randn((S,) + s) * 0.1 for k, s in W.SHAPES["cnn"].items()}; x = torch.randn(S, 5, 784); out = W.forward("cnn", P, x)
    for j in range(S):
        m = nn.Sequential(nn.Unflatten(1, (1, 28, 28)), nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(1568, 64), nn.ReLU(), nn.Linear(64, 10))
        sd = {"1.weight": P["c1w"][j], "1.bias": P["c1b"][j], "4.weight": P["c2w"][j], "4.bias": P["c2b"][j], "8.weight": P["f1w"][j], "8.bias": P["f1b"][j], "10.weight": P["f2w"][j], "10.bias": P["f2b"][j]}; m.load_state_dict(sd)
        assert torch.allclose(m(x[j]), out[j], atol=1e-4)
    n = sum(int(np.prod(s)) for s in W.SHAPES["cnn"].values()); assert n == 105866 and W.cost_table()["cnn"]["body_bytes"]["FP32"] == 4 * n and W.cost_table()["mlp"]["body_bytes"]["INT8"] == 235146

def test_pacing_budget_checker_and_decoder_without_repairs():
    env = W.Env(dict(SMALL, model="cnn"), 1, 1, device=DEV); obs = env.observe(); c = env.cfg; assert abs(obs["round_budget"] - min(c["round_bytes"], c["byte_cap"] / min(c["time_budget_s"] / c["deadline_s"], c["max_rounds"]))) < 1e-6
    for w in (C.DEFAULT_W, dict(C.DEFAULT_W, q4=0.2, w_r=1.0), dict(C.DEFAULT_W, w_b=0.5)):
        act, rep = W.check(obs, C.greedy_decode(obs, w)); assert rep == [] and sum(obs["table"]["frame_bytes"][p] for _, p in act) <= obs["round_budget"] + 1e-6
    act, rep = W.check(obs, [(0, "FP32")] * 2 + [(i, "FP32") for i in range(1, 24)]); assert "duplicate" in [r[0] for r in rep] and "over_bytes" in [r[0] for r in rep]
    nop = W.Env(dict(SMALL, pacing=False), 1, 1, device=DEV).observe(); assert nop["round_budget"] == c["round_bytes"]

def test_accounting_and_no_contributor():
    env = W.Env(dict(SMALL, model="cnn"), 1, 1, device=DEV); t = env.t; env.tr["bw"][t, :] = 100.0; env.tr["bw"][t, 1] = 0.05; env.tr["avail"][:] = True; D = env.cfg["deadline_s"]
    rec = env.step([(0, "INT8"), (1, "FP32")]); assert rec["success"] == [(0, "INT8")] and rec["failed"] == [(1, "FP32")] and abs(rec["dt"] - (D + env.tab["server_accept_s"])) < 1e-9
    P0 = {k: v.clone() for k, v in env.P.items()}; rec = env.step([]); assert rec["no_contributor"] and rec["dt"] == 1.0 and all(torch.equal(P0[k], env.P[k]) for k in P0)

def test_duty_regime_cooldown_changes_future_feasibility_and_calendar_is_what_controllers_see():
    cfg = dict(SMALL, regime="duty", cooldown=4, K=3, duty_dropout=0.0); env = W.Env(cfg, 1, 1, device=DEV); obs = env.observe(); i = int(np.flatnonzero(obs["avail"])[0]); assert np.array_equal(obs["calendar"][0], obs["avail"])
    env.tr["bw"][0, :] = 100.0; env.step([(i, "INT4")])
    for h in range(1, 5):
        o = env.observe(); assert o["cool"][i] == 5 - h and not W.feasible(o, i); a, rep = W.check(o, [(i, "INT4")]); assert a == [] and rep[0][0] == "cooldown"; env.step([])
    assert env.observe()["cool"][i] == 0

def test_solver_equals_enumeration_and_dominates_greedy_on_the_shared_objective():
    rng = np.random.default_rng(0); fb = W.cost_table()["cnn"]["frame_bytes"]; worse = 0
    for trial in range(40):
        V = {(i, p): float(rng.uniform(-0.2, 1.0)) for i in range(7) for p in W.PROF}; V = {k: v for k, v in V.items() if v > 0}; K = 3; cap = float(rng.uniform(1.5e5, 9e5)); bv, _ = C.brute_force(V, fb, K, cap); sel, info = C.solve_round(V, fb, K, cap, 2.0)
        assert info["status"] == "OPTIMAL" and abs(info["objective"] - bv) < 1e-3; used = set(); b = gv = 0.0; cnt = 0
        for k, v in sorted(V.items(), key=lambda kv: -kv[1] / fb[kv[0][1]]):
            if k[0] in used or cnt >= K or b + fb[k[1]] > cap: continue
            used.add(k[0]); b += fb[k[1]]; gv += v; cnt += 1
        assert gv <= bv + 1e-9; worse += gv < bv - 1e-6
    assert worse > 5

def test_replay_and_all_controllers_run_with_zero_repairs_in_both_regimes():
    a = W.run_episode(C.Greedy(), SMALL, 3, 7, device=DEV, keep_log=True); b = W.run_episode(C.Greedy(), SMALL, 3, 7, device=DEV, keep_log=True); assert a["curve"] == b["curve"]
    for cfg in (dict(SMALL, model="mlp", deadline_s=2.0), dict(SMALL, regime="duty", K=3)):
        for ctl in (C.StaticTier(), C.RandomFeasible(1), C.Greedy(estimates="simple"), C.Greedy(), C.CPSAT(), C.Planner(horizon=4)):
            s = W.run_episode(ctl, cfg, 1, 1, device=DEV); assert s["rounds"] > 0 and s["repairs"] == 0 and s["bytes"] <= 12e6 + 1
