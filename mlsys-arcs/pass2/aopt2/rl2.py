"""Pass-2 RL: stable-baselines3 PPO over the SAME feasible decoder as every other controller. The action is a 5-vector in [-1, 1] that shifts the
greedy decoder's weights (w_r, w_d, q8, q4, w_leave) around the untuned defaults; the decoder then returns a feasible assignment, so the common
checker has nothing to repair. Action 0 is exactly the default Greedy scheduler: the policy's initial mean is ~0 (SB3 small-gain output layer), which
is the warm start. Observation: 14 summary features available at decision time. Reward: 100 * accuracy gain * remaining share of the time budget
(sums to 100 * (AUC - initial accuracy)). gamma = 0 is the immediate-reward ablation. Deployment (frozen): deterministic policy mean."""
from __future__ import annotations
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world2 as W, controllers2 as C
import gymnasium as gym
KEYS = ("w_r", "w_d", "q8", "q4", "w_leave"); SPAN = np.array([0.3, 0.5, 0.27, 0.5, 1.0]); LOW = np.array([0.0, 0.0, 0.5, 0.2, 0.0]); HIGH = np.array([1.0, 2.0, 1.0, 1.0, 2.0])
def weights(a):
    base = np.array([C.DEFAULT_W[k] for k in KEYS]); v = np.clip(base + np.clip(a, -1, 1) * SPAN, LOW, HIGH); w = dict(C.DEFAULT_W); w.update(dict(zip(KEYS, [float(x) for x in v]))); return w
def features(obs):
    c = obs["cfg"]; fe = [i for i in range(obs["N"]) if W.feasible(obs, i)]; P4 = [C.p_success(obs, i, "INT4") for i in fe]; P32 = [C.p_success(obs, i, "FP32") for i in fe]; m = lambda x: float(np.mean(x)) if len(x) else 0.0
    return np.array([obs["acc"], obs["time_left"] / c["time_budget_s"], max(obs["bytes_left"], 0) / c["byte_cap"], obs["round"] / c["max_rounds"], len(fe) / obs["N"], m(P4), m(P32), m([obs["window_left"][i] <= 1 for i in fe]),
                     m([min(obs["window_left"][i], 6) / 6 for i in fe]), m([obs["age"][i] / 10 for i in fe]), m([obs["last_loss"][i] / 2.3 for i in fe]), float(np.mean(obs["cool"] > 0)), obs["round_budget"] / c["round_bytes"], m([np.log(obs["bw_obs"][i]) / 3 for i in fe])], np.float32)
class FLEnv(gym.Env):
    def __init__(self, cfg, seed_lo=1000, seed_n=400, device="cuda:0", rank=0):
        self.cfg, self.lo, self.n, self.dev = cfg, seed_lo, seed_n, device; self.rng = np.random.default_rng(1234 + rank); self.observation_space = gym.spaces.Box(-5, 5, (14,), np.float32); self.action_space = gym.spaces.Box(-1, 1, (5,), np.float32); self.env = None
    def reset(self, seed=None, options=None):
        s = int(self.lo + self.rng.integers(self.n)); self.env = W.Env(self.cfg, s, s, "dev", self.dev); return features(self.env.observe()), {}
    def step(self, a):
        env = self.env; obs = env.observe(); act, rep = W.check(obs, C.greedy_decode(obs, weights(np.asarray(a, float)))); a0 = env.curve[-1][2]; rec = env.step(act); TB = env.cfg["time_budget_s"]
        r = 100.0 * (rec["acc"] - a0) * max(0.0, TB - env.elapsed) / TB; info = dict(repairs=len(rep)); 
        if env.done: info["summary"] = dict(auc=env.summary()["auc"]); return np.zeros(14, np.float32), r, True, False, info
        return features(env.observe()), r, False, False, info
class RLController(C.Base):
    def __init__(self, model, name="ppo_sb3", deterministic=True): self.m = model; self.name = name; self.det = deterministic
    def act(self, obs):
        a, _ = self.m.predict(features(obs), deterministic=self.det); return C.greedy_decode(obs, weights(np.asarray(a, float)))
def make_env(cfg, rank):
    def f(): return FLEnv(cfg, device=f"cuda:{rank % 2}", rank=rank)
    return f
if __name__ == "__main__":
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
    from stable_baselines3.common.callbacks import BaseCallback
    cfg = json.loads(sys.argv[1]); gamma = float(sys.argv[2]); steps = int(sys.argv[3]); out = sys.argv[4]; n_envs = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    class Log(BaseCallback):
        def __init__(self): super().__init__(); self.auc = []; self.rep = 0; self.hist = []; self.t0 = time.time()
        def _on_step(self):
            for info in self.locals["infos"]:
                self.rep += info.get("repairs", 0)
                if "summary" in info: self.auc.append(info["summary"]["auc"])
            return True
        def _on_rollout_end(self):
            self.hist.append(dict(steps=int(self.num_timesteps), episodes=len(self.auc), auc_last20=float(np.mean(self.auc[-20:])) if self.auc else None, repairs=int(self.rep), wall_s=time.time() - self.t0)); print(json.dumps(self.hist[-1]), flush=True)
    venv = VecMonitor(SubprocVecEnv([make_env(cfg, r) for r in range(n_envs)], start_method="spawn")); cb = Log()
    model = PPO("MlpPolicy", venv, gamma=gamma, n_steps=128, batch_size=128, n_epochs=6, learning_rate=3e-4, ent_coef=0.0, policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.2), seed=0, device="cpu", verbose=0)
    model.learn(total_timesteps=steps, callback=cb); model.save(out); json.dump(dict(gamma=gamma, steps=steps, hist=cb.hist, episodes=len(cb.auc), auc_all=cb.auc, repairs=cb.rep, wall_s=time.time() - cb.t0, cfg=cfg), open(out + ".json", "w")); venv.close()
