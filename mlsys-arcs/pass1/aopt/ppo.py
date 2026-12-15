"""RL controller: PPO (clipped surrogate, GAE) written from scratch in PyTorch (stable-baselines3 is not installed).
Same feasible action space as every other controller: per client one of {skip, FP32, INT8, INT4}; the proposal is ordered by selection
probability and passed through world.check(), which enforces K, the byte budget, availability and tokens. Observation: the same quantities
the non-RL schedulers use (availability, tokens, heartbeat bandwidth/load, tier, size, last loss, age, predicted success probability of each
profile from the measured cost table, remaining budgets). Reward: 100 * (accuracy gain of the round) * (remaining share of the time budget),
whose sum is 100 * (AUC - initial accuracy) up to discretisation. gamma = 0 gives the immediate-reward ablation of the same policy interface.
The stored action is the EXECUTED one (proposals removed by the common checker count as 'skip'); its log-probability under the sampling policy is used (repairs are logged; disclosed approximation)."""
from __future__ import annotations
import json, math, os, sys, time
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aopt import world as W, controllers as C
FD, GD = 16, 4


def featurize(obs):
    N = obs["N"]; c = obs["cfg"]; f = np.zeros((N, FD), np.float32); mask = np.zeros(N, bool)
    for i in range(N):
        ok = bool(obs["avail"][i]) and obs["tokens"][i] > 0; mask[i] = ok; t = W.TIERS.index(obs["tiers"][i])
        f[i, 0] = ok; f[i, 1] = min(obs["tokens"][i], c["token_cap"]) / c["token_cap"] if c["tokens"] else 1.0; f[i, 2] = math.log(obs["bw_obs"][i]) / 3.0; f[i, 3] = obs["load_obs"][i] - 1.0; f[i, 4 + t] = 1.0
        f[i, 9] = math.sqrt(obs["n"][i] / obs["n"].mean()); f[i, 10] = obs["last_loss"][i] / math.log(10.0); f[i, 11] = obs["age"][i] / 10.0; f[i, 12] = obs["n_part"][i] / 10.0
        if ok:
            for j, p in enumerate(W.PROF): f[i, 13 + j] = C.p_success(obs, i, p, "measured")
    g = np.array([obs["time_left"] / c["time_budget_s"], max(obs["bytes_left"], 0) / c["byte_cap"], obs["round"] / c["max_rounds"], obs["acc"]], np.float32); return f, mask, g


class Policy(nn.Module):
    def __init__(self, h=64):
        super().__init__(); self.enc = nn.Sequential(nn.Linear(FD + GD, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh()); self.head = nn.Sequential(nn.Linear(2 * h, h), nn.Tanh(), nn.Linear(h, 4)); self.val = nn.Sequential(nn.Linear(h + GD, h), nn.Tanh(), nn.Linear(h, 1))
        with torch.no_grad(): self.head[-1].weight.mul_(0.1); self.head[-1].bias.copy_(torch.tensor([2.0, 0.0, 0.0, 0.0]))
    def forward(self, f, mask, g):
        """f (B,N,FD), mask (B,N), g (B,GD) -> logits (B,N,4) with infeasible clients forced to 'skip', value (B,)"""
        e = self.enc(torch.cat([f, g[:, None, :].expand(-1, f.shape[1], -1)], -1)); pool = e.mean(1); lg = self.head(torch.cat([e, pool[:, None, :].expand_as(e)], -1))
        lg = torch.where(mask[..., None], lg, torch.tensor([0.0, -1e9, -1e9, -1e9])); return lg, self.val(torch.cat([pool, g], -1))[:, 0]


def propose(logits, choice):
    """Common decoder from per-client categorical choices to an ordered proposal."""
    p = torch.softmax(logits, -1); sel = [(i, int(choice[i])) for i in range(len(choice)) if int(choice[i]) > 0]; sel.sort(key=lambda t: float(p[t[0], 0])); return [(i, W.PROF[c - 1]) for i, c in sel]


class PPOController(C.Base):
    def __init__(self, state, name="ppo", sample=False, seed=0): self.pi = Policy(); self.pi.load_state_dict(state); self.pi.eval(); self.name = name; self.sample = sample; self.g = torch.Generator().manual_seed(seed)
    def act(self, obs):
        f, m, g = featurize(obs)
        with torch.no_grad(): lg, _ = self.pi(torch.from_numpy(f)[None], torch.from_numpy(m)[None], torch.from_numpy(g)[None])
        ch = torch.multinomial(torch.softmax(lg[0], -1), 1, generator=self.g)[:, 0] if self.sample else lg[0].argmax(-1); return propose(lg[0], ch)


def rollout(args):
    state, cfg, seed, trace, dev, rs = args; torch.manual_seed(rs); pi = Policy(); pi.load_state_dict(state); pi.eval(); env = W.Env(cfg, seed, trace, "dev", dev); TB = env.cfg["time_budget_s"]; traj = []; nrep = 0
    while not env.done:
        obs = env.observe(); f, m, g = featurize(obs)
        with torch.no_grad(): lg, v = pi(torch.from_numpy(f)[None], torch.from_numpy(m)[None], torch.from_numpy(g)[None])
        d = torch.distributions.Categorical(logits=lg[0]); ch = d.sample(); act, rep = W.check(obs, propose(lg[0], ch)); nrep += len(rep); a0 = env.curve[-1][2]; rec = env.step(act)
        ex = torch.zeros_like(ch)                                   # the EXECUTED action: proposals removed by the common checker are recorded as 'skip'
        for i, p in act: ex[i] = 1 + W.PROF.index(p)
        ch = ex; lp = float(d.log_prob(ch).sum())
        traj.append((f, m, g, ch.numpy(), lp, 100.0 * (rec["acc"] - a0) * max(0.0, TB - env.elapsed) / TB, float(v[0])))
    s = env.summary(); return traj, dict(auc=s["auc"], bytes=s["bytes"], failures=s["failures"], successes=s["successes"], repairs=nrep, rounds=s["rounds"])


def demo(args):
    """One greedy_measured episode on a training seed; returns (features, mask, globals, executed action) per round for the imitation warm start."""
    cfg, seed, dev = args; env = W.Env(cfg, seed, seed, "dev", dev); ctl = C.Greedy(); out = []
    while not env.done:
        obs = env.observe(); f, m, g = featurize(obs); act, _ = W.check(obs, ctl.act(obs)); ex = np.zeros(obs["N"], np.int64)
        for i, p in act: ex[i] = 1 + W.PROF.index(p)
        out.append((f, m, g, ex)); env.step(act)
    return out


def train(cfg, gamma, iters, out, workers=6, eps_per_iter=12, lam=0.95, lr=3e-4, clip=0.2, ent=0.001, seed=0, train_seed_lo=1000, train_seed_n=400, bc_episodes=36):
    import multiprocessing as mp
    torch.manual_seed(seed); rng = np.random.default_rng(seed); pi = Policy(); opt = torch.optim.Adam(pi.parameters(), lr=lr); pool = mp.get_context("spawn").Pool(workers); hist = []; t0 = time.time(); n_eps = 0; n_steps = 0; bc = {}
    if bc_episodes:                                    # imitation warm start from the greedy_measured scheduler (disclosed; its episodes are charged to RL training)
        data = [x for ep in pool.map(demo, [(cfg, int(train_seed_lo + rng.integers(train_seed_n)), f"cuda:{e % 2}") for e in range(bc_episodes)]) for x in ep]
        F = torch.tensor(np.array([d[0] for d in data])); M = torch.tensor(np.array([d[1] for d in data])); G = torch.tensor(np.array([d[2] for d in data])); A = torch.tensor(np.array([d[3] for d in data])); bopt = torch.optim.Adam(pi.parameters(), lr=2e-3)
        for it in range(400):
            lg, _ = pi(F, M, G); loss = nn.functional.cross_entropy(lg.reshape(-1, 4), A.reshape(-1)); bopt.zero_grad(); loss.backward(); bopt.step()
        with torch.no_grad(): agree = float((pi(F, M, G)[0].argmax(-1) == A).float().mean())
        bc = dict(bc_episodes=bc_episodes, bc_states=len(data), bc_agreement=agree, bc_wall_s=time.time() - t0); n_eps += bc_episodes; print(json.dumps(bc), flush=True)
    for it in range(iters):
        st = {k: v.clone() for k, v in pi.state_dict().items()}; jobs = []
        for e in range(eps_per_iter):
            s = int(train_seed_lo + rng.integers(train_seed_n)); jobs.append((st, cfg, s, s, f"cuda:{e % 2}", int(rng.integers(1 << 30))))
        res = pool.map(rollout, jobs); F, M, G, A, LP, ADV, RET = [], [], [], [], [], [], []
        for traj, _ in res:
            r = np.array([t[5] for t in traj]); v = np.array([t[6] for t in traj] + [0.0]); adv = np.zeros(len(r)); last = 0.0
            for t in reversed(range(len(r))): delta = r[t] + gamma * v[t + 1] - v[t]; last = delta + gamma * lam * last; adv[t] = last
            F += [t[0] for t in traj]; M += [t[1] for t in traj]; G += [t[2] for t in traj]; A += [t[3] for t in traj]; LP += [t[4] for t in traj]; ADV += list(adv); RET += list(adv + v[:-1])
        F, M, G, A = torch.tensor(np.array(F)), torch.tensor(np.array(M)), torch.tensor(np.array(G)), torch.tensor(np.array(A)); LP = torch.tensor(LP, dtype=torch.float32); ADV = torch.tensor(ADV, dtype=torch.float32); RET = torch.tensor(RET, dtype=torch.float32)
        ADVn = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        for ep in range(8):
            lg, v = pi(F, M, G); d = torch.distributions.Categorical(logits=lg); lp = d.log_prob(A).sum(1); ratio = torch.exp(lp - LP); loss = -torch.min(ratio * ADVn, torch.clamp(ratio, 1 - clip, 1 + clip) * ADVn).mean() + 0.5 * ((v - RET) ** 2).mean() - ent * (d.entropy() * M).sum(1).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pi.parameters(), 0.5); opt.step()
        n_eps += len(res); n_steps += len(LP); h = dict(iter=it, episodes=n_eps, env_steps=n_steps, fl_runs=n_eps, auc=float(np.mean([s["auc"] for _, s in res])), bytes=float(np.mean([s["bytes"] for _, s in res])), failures=float(np.mean([s["failures"] for _, s in res])),
                                                        repairs=float(np.mean([s["repairs"] for _, s in res])), wall_s=time.time() - t0); hist.append(h)
        if it % 5 == 0 or it == iters - 1: print(json.dumps(h), flush=True); torch.save(dict(state=pi.state_dict(), hist=hist, gamma=gamma, cfg=cfg), out)
    pool.close(); torch.save(dict(state=pi.state_dict(), hist=hist, gamma=gamma, cfg=cfg, train_wall_s=time.time() - t0, episodes=n_eps, env_steps=n_steps, bc=bc), out)


if __name__ == "__main__":
    cfg = json.loads(sys.argv[1]); train(cfg, float(sys.argv[2]), int(sys.argv[3]), sys.argv[4], seed=int(sys.argv[5]) if len(sys.argv) > 5 else 0, workers=int(sys.argv[6]) if len(sys.argv) > 6 else 6)
