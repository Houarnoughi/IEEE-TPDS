import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aopt import search as S
class FakePool:
    def map(self, f, args): return [dict(theta=[float(x) for x in a[0]], auc=0.5 + 0.35 * (1 - (a[0][0] - 0.3) ** 2) * (0.4 + 0.6 * a[0][1]), bytes=80e6 * (0.1 + 0.8 * a[0][1]), final_acc=0, per_run=[], fl_runs=3, seconds=0.0) for a in args]
def test_hypervolume_and_dominance():
    assert abs(S.hypervolume(np.array([[0.5, 0.5]])) - 0.25) < 1e-12 and abs(S.hypervolume(np.array([[1, 0.5], [0.5, 1], [0.4, 0.4], [-1, 2]])) - 0.75) < 1e-12
    assert list(S.nondominated(np.array([[1, 0], [0, 1], [0.5, 0.5], [0.4, 0.4]]))) == [True, True, True, False]
def test_all_four_methods_respect_the_budget_and_share_the_initial_design():
    hv = {}
    for name, fn in S.METHODS.items():
        B = S.Budget(FakePool(), [(1, 1)], {}, "dev", 40); init = S.lhs(12, np.random.default_rng(1)); fn(B, np.random.default_rng(2), init)
        assert len(B.hist) == 40 and np.allclose(B.X()[:12], init, atol=1e-6) and np.all((B.X() >= 0) & (B.X() <= 1)); hv[name] = S.hypervolume(B.F())
    assert all(v > 0.2 for v in hv.values()) and hv["mobo_gp_parego"] >= hv["random"] - 0.05
def test_gp_fits_and_duplicates_are_charged():
    rng = np.random.default_rng(0); X = rng.random((30, 6)); y = np.sin(3 * X[:, 0]) + 0.01 * rng.normal(size=30); gp = S.GP(X, y); m, s = gp.predict(X); assert np.corrcoef(m, y)[0, 1] > 0.98
    B = S.Budget(FakePool(), [(1, 1)], {}, "dev", 10); t = np.full(6, 0.5); B.evaluate([t, t]); assert len(B.hist) == 2 and len(B.cache) == 1 and B.cache_hits >= 1
def test_finalists_rule():
    hist = [dict(theta=[i], auc=a, bytes=b) for i, (a, b) in enumerate([(0.80, 60e6), (0.78, 20e6), (0.70, 5e6), (0.75, 50e6)])]; f = S.finalists(hist, 0.79); assert f["max_auc"] == [0] and f["min_bytes_at_anchor_quality"] == [1]
