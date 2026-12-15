import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "aopt2"))
import world2 as W, controllers2 as C, rl2 as R
def test_zero_action_is_default_greedy_and_every_action_decodes_without_repair():
    assert R.weights(np.zeros(5)) == C.DEFAULT_W
    env = R.FLEnv(dict(max_rounds=5, time_budget_s=60.0, eval_n=2000, regime="duty", K=3), device="cpu"); o, _ = env.reset(); assert o.shape == (14,); rng = np.random.default_rng(0); rep = 0; done = False
    while not done:
        o, r, done, _, info = env.step(rng.uniform(-1, 1, 5)); rep += info["repairs"]
    assert rep == 0 and "summary" in info
    from stable_baselines3 import PPO
    m = PPO("MlpPolicy", env, n_steps=8, batch_size=8, policy_kwargs=dict(log_std_init=-1.2), device="cpu"); a, _ = m.predict(o, deterministic=True); assert np.abs(a).max() < 0.2          # initial mean ~ 0: warm start = default Greedy
