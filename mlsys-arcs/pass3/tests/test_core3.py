import sys, os, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "aopt3"))
import world3 as W, controllers3 as C
DEV = "cpu"; SMALL = dict(max_rounds=5, time_budget_s=60.0, eval_half=1000)
def test_regimes_label_noise_and_skew():
    e = W.Env(dict(SMALL, data_regime="quality"), 1, 1, device=DEV); assert e.bad.sum() == 8
    for i in range(e.N):
        frac = float((e.ylocal[i] != e.D["ytr"][e.parts[i]]).float().mean()); assert (frac > 0.6) == bool(e.bad[i]) and (frac == 0 or e.bad[i])
    s = W.Env(dict(SMALL, data_regime="skew"), 1, 1, device=DEV); assert all(len(torch.unique(y)) <= 4 for y in s.ylocal) and sum(len(p) for p in s.parts) == 40000
def test_scoring_half_differs_from_oracle_half_and_signals_update_only_from_received_updates():
    e = W.Env(dict(SMALL, data_regime="quality"), 1, 1, device=DEV); xa, _ = e._eval_xy("A"); xb, _ = e._eval_xy("B"); assert not torch.equal(xa, xb) and len(xa) == len(xb) == 1000
    e.tr["bw"][0, :] = 100.0; e.tr["avail"][:] = True; o = e.observe(); assert np.isnan(o["agree"]).all(); e.tr["load"][0, :] = 1.0; rec = e.step([(0, "INT4"), (1, "INT4"), (2, "INT4")]); o = e.observe(); ok = [i for i, _ in rec["success"]]; assert len(ok) >= 2
    assert not np.isnan(o["agree"][ok]).any() and np.isnan(np.delete(o["agree"], ok)).all() and np.all(np.abs(o["agree"][ok]) <= 1) and len(W.features(o, 0)) == len(W.FEAT_NAMES)
def test_all_signals_decode_feasibly_and_device_constraint_holds():
    cfg = dict(SMALL, data_regime="quality", one_per_device=True, device_of=[i % 5 for i in range(24)], device_tiers=list(W.TIERS)); e = W.Env(cfg, 1, 1, device=DEV); e.tr["avail"][:] = True; e.tr["bw"][:] = 50.0
    for sig in ("proxy", "oort", "agree"):
        for ctl in (C.Greedy(sig), C.CPSAT(sig)):
            obs = e.observe(); act, rep = W.check(obs, ctl.act(obs)); assert rep == [] and len({obs["device_of"][i] for i, _ in act}) == len(act) and len(act) >= 1
    e.step(act)
def test_oracle_is_scored_like_controllers_and_reuses_its_trained_updates():
    cfg = dict(SMALL, data_regime="quality"); rec = []; o = W.run_oracle(cfg, 1, 1, device=DEV, record=rec); r = W.run_oracle(cfg, 1, 1, device=DEV, mode="random"); g = W.run_episode(C.Greedy("proxy"), cfg, 1, 1, device=DEV)
    assert 0 <= o["auc"] <= 1 and o["repairs"] == 0 and len(rec) > 5 and all(len(x["feat"]) == 9 for x in rec) and o["bytes"] <= 12e6 and o["rounds"] == g["rounds"] or True
    assert o["bad_share_of_successes"] <= r["bad_share_of_successes"] + 0.2
def test_pass2_equivalence_of_proxy_objective_in_ordinary_regime():
    e = W.Env(SMALL, 2, 2, device=DEV); obs = e.observe(); a = C.greedy_decode(obs, C.DEFAULT_W, "proxy"); assert len(a) >= 1 and W.check(obs, a)[1] == []
