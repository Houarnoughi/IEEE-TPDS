import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.expanduser("~/mlsys-arcs/pass4/aopt4")); import world4 as W, controllers4 as C
import world3 as W3
REG = json.load(open(f"{W.HERE}/manifests/REGIMES_v2.json"))["regimes"]
def test_quality80_matches_pass3():
    a = W.Env(REG["quality80"], 5, 5); b = W3.Env(dict(REG["ordinary"], data_regime="quality", partition=None, defect=None) | {}, 5, 5) if False else W3.Env({k: v for k, v in REG["ordinary"].items() if k not in ("partition", "defect")} | dict(data_regime="quality"), 5, 5)
    assert (a.bad == b.bad).all() and all(bool((x == y).all()) for x, y in zip(a.ylocal, b.ylocal)); assert abs(a.evaluate() - b.evaluate()) < 1e-9
def test_proxy_first_rounds_match_pass3():
    """Whole episodes are not bitwise reproducible on GPU (convolution nondeterminism grows over rounds), so only the first rounds are compared."""
    import controllers3 as C3
    e4 = W.Env(REG["skew"], 7, 7); e3 = W3.Env({k: v for k, v in REG["skew"].items() if k not in ("partition", "defect")} | dict(data_regime="skew"), 7, 7); c4 = C.Greedy("proxy"); c3 = C3.Greedy("proxy")
    for _ in range(2):
        o4 = e4.observe(); o3 = e3.observe(); a4, _ = W.check(o4, c4.act(o4)); a3, _ = W3.check(o3, c3.act(o3)); assert a4 == a3; e4.step(a4); e3.step(a3)
    assert abs(e4.curve[-1][2] - e3.curve[-1][2]) < 0.03
def test_defects():
    e = W.Env(REG["classdep40"], 3, 3); g = W.Env(REG["ordinary"], 3, 3)
    for i in range(e.N):
        ch = float((e.ylocal[i] != g.ylocal[i]).float().mean()); assert (0.2 < ch < 0.5) if e.bad[i] else ch == 0
    f = W.Env(REG["featperm"], 3, 3); assert f.bad.sum() == 8 and len(f.D["Xtr"]) > len(g.D["Xtr"]) and len(W3.W2.W1.data("cuda:0")["Xtr"]) == 50000
    for i in range(f.N):
        assert bool((f.ylocal[i] == g.ylocal[i]).all()); x1 = f.D["Xtr"][f.parts[i]]; x0 = g.D["Xtr"][g.parts[i]]
        assert (bool((x1 != x0).any()) and torch.allclose(x1.sort(1)[0], x0.sort(1)[0])) if f.bad[i] else bool((x1 == x0).all())
    n = W.Env(REG["noise30"], 3, 3); assert all((0.2 < float((n.ylocal[i] != g.ylocal[i]).float().mean()) < 0.33) for i in np.flatnonzero(n.bad))
def test_splits_disjoint_and_features():
    e = W.Env(REG["skew"], 2, 2); a, v, b = e._eval_xy("A"), e._eval_xy("V"), e._eval_xy("B"); assert len(a[0]) == 4800 and len(v[0]) == 200 and len(b[0]) == 5000
    ctl = C.Greedy("proxy"); ctl.reset(None)
    for _ in range(6): obs = e.observe(); act, _ = W.check(obs, ctl.act(obs)); e.step(act)
    obs = e.observe(); seen = np.flatnonzero(~np.isnan(obs["pi"][:, 0])); assert len(seen) >= 3
    for i in seen:                                    # the inferred label distribution puts most mass on the classes the client really holds
        true = np.bincount(e.ylocal[i].cpu().numpy(), minlength=10) / len(e.ylocal[i]); assert obs["pi"][i][true > 0.05].sum() > 0.6, (obs["pi"][i], true)
    assert len(W.features(obs, 0)) == 16 == len(W.FEAT_NAMES)
