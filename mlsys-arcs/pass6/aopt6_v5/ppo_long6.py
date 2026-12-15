"""POST HOC (2026-11-25): one more PPO policy for coupled regime A, as the pass-2 policy (same environment, features, network, learning rate,
discount 0.99) but with an entropy bonus (ent_coef 0.01 instead of 0) and 8 times the training steps (240,000 instead of 30,000).
All environments on one GPU (cuda:<gpu>). Usage (pass-2 venv): ppo_long6.py <gpu> [steps] [ent_coef]"""
import sys, os, json, time, numpy as np
P2 = os.path.expanduser("~/mlsys-arcs/pass2"); sys.path.insert(0, f"{P2}/aopt2"); import rl2 as R
H6 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); GPU = sys.argv[1]; STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 240000; ENT = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
CFG = {"model": "cnn", "deadline_s": 4.0, "time_budget_s": 120.0, "byte_cap": 12000000.0, "regime": "duty", "K": 3, "cooldown": 4}
def mk(rank):
    def f(): return R.FLEnv(CFG, device=f"cuda:{GPU}", rank=rank)
    return f
if __name__ == "__main__":
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
    from stable_baselines3.common.callbacks import BaseCallback
    out = f"{H6}/out/rl/ppo_dutyA_ent"
    class Log(BaseCallback):
        def __init__(self): super().__init__(); self.auc = []; self.rep = 0; self.hist = []; self.t0 = time.time()
        def _on_step(self):
            for info in self.locals["infos"]:
                self.rep += info.get("repairs", 0)
                if "summary" in info: self.auc.append(info["summary"]["auc"])
            return True
        def _on_rollout_end(self):
            self.hist.append(dict(steps=int(self.num_timesteps), episodes=len(self.auc), auc_last20=float(np.mean(self.auc[-20:])) if self.auc else None, wall_s=time.time() - self.t0)); print(json.dumps(self.hist[-1]), flush=True)
            if len(self.hist) % 20 == 0: self.model.save(out + "_ckpt")
    venv = VecMonitor(SubprocVecEnv([mk(r) for r in range(4)], start_method="spawn")); cb = Log()
    model = PPO("MlpPolicy", venv, gamma=0.99, n_steps=128, batch_size=128, n_epochs=6, learning_rate=3e-4, ent_coef=ENT, policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.2), seed=0, device="cpu", verbose=0)
    model.learn(total_timesteps=STEPS, callback=cb); model.save(out); json.dump(dict(gamma=0.99, steps=STEPS, ent_coef=ENT, hist=cb.hist, episodes=len(cb.auc), auc_all=cb.auc, repairs=cb.rep, wall_s=time.time() - cb.t0, cfg=CFG), open(out + ".json", "w")); venv.close()
