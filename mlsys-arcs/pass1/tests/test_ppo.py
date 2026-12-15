import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aopt import world as W, ppo as R
def test_ppo_policy_respects_mask_and_runs_through_common_evaluator():
    cfg = dict(max_rounds=5, time_budget_s=30.0, eval_n=2000, tokens=True); env = W.Env(cfg, 1, 1, device="cpu"); obs = env.observe(); f, m, g = R.featurize(obs); pi = R.Policy()
    lg, v = pi(torch.from_numpy(f)[None], torch.from_numpy(m)[None], torch.from_numpy(g)[None]); assert lg.shape == (1, 24, 4) and torch.all(lg[0][~torch.from_numpy(m)].argmax(-1) == 0)
    ch = torch.distributions.Categorical(logits=lg[0]).sample(); prop = R.propose(lg[0], ch); act, rep = W.check(obs, prop); assert all(obs["avail"][i] for i, _ in act) and len(act) <= 6
    s = W.run_episode(R.PPOController(pi.state_dict()), cfg, 1, 1, device="cpu"); assert s["rounds"] > 0
    traj, summ = R.rollout((pi.state_dict(), cfg, 1, 1, "cpu", 0)); assert len(traj) == summ["rounds"] and abs(sum(t[5] for t in traj)) < 100
