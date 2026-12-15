import sys, os, json, subprocess, numpy as np, torch
sys.path.insert(0, os.path.expanduser("~/mlsys-arcs/pass5/aopt5")); import world5 as W, controllers5 as C
REG = json.load(open(f"{W.HERE}/manifests/REGIMES_v1.json"))["regimes"]
def test_validation_set_provenance():
    e = W.Env(REG["ordinary"], 3, 3, "heldout"); Xv, yv = e._eval_xy("V"); assert torch.equal(Xv, e.D["Xdev"][4800:5000]) and len(e._eval_xy("B")[0]) == 5000 and torch.equal(e._eval_xy("B")[0], e.D["Xtest"][5000:10000])
    p = W.Env(dict(REG["ordinary"], val_source="pool"), 3, 3, "heldout"); assert torch.equal(p._eval_xy("V")[0], p.D["Xtest"][4800:5000])
    m = W.Env(dict(REG["ordinary"], val_mislabel=0.25), 3, 3, "heldout"); d = float((m._eval_xy("V")[1] != yv).float().mean()); assert 0.15 < d < 0.35 and torch.equal(m._eval_xy("V")[0], Xv)
    s = W.Env(dict(REG["ordinary"], val_shift=True), 3, 3, "heldout"); assert len(s._eval_xy("V")[1]) == 200 and int(s._eval_xy("V")[1].max()) <= 4
def test_new_defects():
    g = W.Env(REG["ordinary"], 4, 4); d = W.Env(REG["dup"], 4, 4); r = W.Env(REG["remap"], 4, 4); assert d.bad.sum() == 8 == r.bad.sum()
    for i in range(g.N):
        assert (len(torch.unique(d.parts[i])) <= 16) if d.bad[i] else torch.equal(d.parts[i], g.parts[i]); assert len(d.parts[i]) == len(g.parts[i])
        if d.bad[i]: assert torch.equal(d.ylocal[i], g.D["ytr"][d.parts[i]])                      # duplicated images keep their true labels
        if r.bad[i]:
            for c in torch.unique(g.ylocal[i]).tolist(): t = torch.unique(r.ylocal[i][g.ylocal[i] == c]); assert len(t) == 1 and int(t) != c
        else: assert torch.equal(r.ylocal[i], g.ylocal[i])
def test_rule_downranks_high_loss():
    e = W.Env(REG["ordinary"], 5, 5); obs = e.observe(); obs["n_part"][:] = 1; obs["last_loss"][:] = np.linspace(0.3, 0.5, e.N); obs["last_loss"][7] = 2.0; cl = list(range(e.N))
    for sig in ("rule:excl:1.0", "rule:inv:1.0"): u = C.utility(obs, sig, cl); assert u[7] < 0.3 * np.median(u)
def test_prior_work_hooks():
    e = W.Env(dict(REG["quality80"], agg="fltrust"), 6, 6); ctl, _ = C.make("proxy"); P0 = {k: v.clone() for k, v in e.P.items()}; obs = e.observe(); act, _ = W.check(obs, ctl.act(obs)); e.step(act); assert any(not torch.equal(P0[k], e.P[k]) for k in P0) and np.isfinite(e.ts[[i for i, _ in act]]).any()
    c = W.Env(dict(REG["quality80"], agg="clipfl", clip_p=0.33), 6, 6)
    while c.t < 11 and not c.done: obs = c.observe(); act, _ = W.check(obs, ctl.act(obs)); c.step(act)
    assert 0 < c.pruned.sum() <= 8 and not any(i in np.flatnonzero(c.pruned) for i, _ in W.check(c.observe(), ctl.act(c.observe()))[0])
def test_femnist_writers_disjoint_and_partition():
    Z = np.load(f"{W.HERE}/data/femnist_digits.npz"); a, b, c = set(Z["client_writers"].tolist()), set(Z["dev_writers"].tolist()), set(Z["test_writers"].tolist()); assert len(a) == 600 and not (a & b) and not (a & c) and not (b & c) and len(Z["xdev"]) == 10000 == len(Z["xtest"])
    code = "import sys; sys.path.insert(0, 'aopt5'); import json, numpy as np, world5 as W; W.use_femnist(); Z = np.load('data/femnist_digits.npz'); e = W.Env(json.load(open('manifests/REGIMES_v1.json'))['regimes']['fem_noise30'], 9, 9); ws = [np.unique(Z['wtr'][p.cpu().numpy()]) for p in e.parts]; assert all(len(w) == 1 for w in ws) and len({int(w[0]) for w in ws}) == 24 and e.bad.sum() == 8 and e.D['Xtr'].shape[0] == len(Z['xtr']); print('ok')"
    assert subprocess.run([sys.executable, "-c", code], cwd=W.HERE, capture_output=True, text=True).stdout.strip().endswith("ok")
