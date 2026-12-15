"""Development-only check of the SB3 PPO policies (duty_A regime, dev seeds 100-109, frozen deterministic deployment) against their warm start (default Greedy)."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world2 as W, controllers2 as C, rl2 as R
from math import sqrt
from stable_baselines3 import PPO
cfg = json.load(open(f"{W.HERE}/manifests/COUPLING_GATE_v1.json"))["regimes"]["duty_A"]; SEEDS = range(100, 110); out = {}
def ev(mk): return [W.run_episode(mk(), cfg, s, s, "dev", "cuda:0") for s in SEEDS]
runs = {"greedy_default (warm start)": ev(lambda: C.Greedy())}
for nm in ("long", "myopic"):
    m = PPO.load(f"{W.HERE}/out/rl/ppo_dutyA_{nm}", device="cpu"); runs[f"ppo_{nm}"] = ev(lambda: R.RLController(m, name=f"ppo_{nm}")); tr = json.load(open(f"{W.HERE}/out/rl/ppo_dutyA_{nm}.json")); a = tr["auc_all"]
    out[f"train_{nm}"] = dict(steps=tr["steps"], episodes=tr["episodes"], wall_min=tr["wall_s"] / 60, repairs=tr["repairs"], train_auc_first50=float(np.mean(a[:50])), train_auc_last50=float(np.mean(a[-50:])))
    print(f"ppo_{nm}: training {tr['steps']} env steps, {tr['episodes']} FL episodes, {tr['wall_s']/60:.1f} min, repairs during training {tr['repairs']}; training-seed AUC first 50 episodes {100*np.mean(a[:50]):.2f} -> last 50 {100*np.mean(a[-50:]):.2f}")
for k, v in runs.items(): print(f"  {k:28s} dev AUC {100*np.mean([r['auc'] for r in v]):.2f} (SD {100*np.std([r['auc'] for r in v], ddof=1):.2f}) repairs {np.mean([r['repairs'] for r in v]):.1f} decision {np.mean([r['decision_ms_mean'] for r in v]):.2f} ms (max {np.max([r['decision_ms_max'] for r in v]):.1f}) succ {np.mean([r['successes'] for r in v]):.0f} fail {np.mean([r['failures'] for r in v]):.1f}")
A = lambda k: np.array([r["auc"] for r in runs[k]])
for a, b in (("ppo_long", "greedy_default (warm start)"), ("ppo_myopic", "greedy_default (warm start)"), ("ppo_long", "ppo_myopic")):
    d = 100 * (A(a) - A(b)); hw = 2.262 * d.std(ddof=1) / sqrt(10); out[f"{a} - {b}"] = dict(mean=float(d.mean()), sd=float(d.std(ddof=1)), lo=float(d.mean() - hw), hi=float(d.mean() + hw), pos=int((d > 0).sum())); print(f"  {a} - {b}: {d.mean():+.2f} pp SD {d.std(ddof=1):.2f} 95% t [{d.mean()-hw:+.2f}, {d.mean()+hw:+.2f}] pos {(d>0).sum()}/10")
out["auc"] = {k: [r["auc"] for r in v] for k, v in runs.items()}; out["decision_ms"] = {k: float(np.mean([r["decision_ms_mean"] for r in v])) for k, v in runs.items()}; json.dump(out, open(f"{W.HERE}/out/rl/dev_eval.json", "w"), indent=1)
