import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "aopt2"))
import search2 as S
class FakePool:
    def map(self, f, args): return [dict(theta=[float(x) for x in a[0]], auc=0.5 + 0.35 * (1 - (a[0][0] - 0.3) ** 2) * (0.4 + 0.6 * a[0][1]), bytes=40e6 * (0.1 + 0.8 * a[0][1]), final_acc=0, per_run=[], fl_runs=3, seconds=0.0) for a in args]
def test_all_methods_including_botorch_and_pymoo_respect_budget_and_shared_init():
    hv = {}
    for name, fn in S.METHODS.items():
        B = S.Budget(FakePool(), [(1, 1)], {}, "dev", 32); init = S.lhs(12, np.random.default_rng(1)); fn(B, np.random.default_rng(2), init)
        assert len(B.hist) == 32 and np.allclose(B.X()[:12], init, atol=1e-6) and B.X().shape[1] == 5 and np.all((B.X() >= 0) & (B.X() <= 1)), name; hv[name] = S.hypervolume(B.F())
    assert all(v > 0.2 for v in hv.values()) and hv["qlognehvi"] >= hv["random"] - 0.03, hv
def test_finalist_rule_and_fallback():
    hist = [dict(theta=[i], auc=a, bytes=b) for i, (a, b) in enumerate([(0.80, 30e6), (0.78, 10e6), (0.70, 5e6), (0.79, 12e6)])]; anc = dict(theta=[9], auc=0.785, bytes=12e6)
    f = S.finalists(hist, anc); assert f["best_auc_within_anchor_bytes"] == [3] and f["fewest_bytes_at_anchor_auc"] == [3]
    assert S.finalists(hist[2:3], anc) == {"best_auc_within_anchor_bytes": [2], "fewest_bytes_at_anchor_auc": [9]}
