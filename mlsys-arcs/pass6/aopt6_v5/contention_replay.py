"""POST HOC (2026-11-25): does a concurrent-download term in the cost model matter? Replay of the four physical ResNet-18 pairs (setup ctl_cifar).
World: the replay of each pair, plus the contention observed on the devices in THAT pair: every board job takes a_world * (boards receiving the
model in the round - 1) seconds longer (a_world fitted on the Pi 5 and Pi 4B jobs of that pair's two device episodes).
Scheduler arms: nominal costs; measured costs (cost table profiled one board at a time, as on the devices); measured costs + download term
(fixed overhead of the board tiers raised by 2 * a_model, i.e. assuming all three boards receive; a_model fitted LEAVE-ONE-PAIR-OUT on the other
three pairs). Usage: contention_replay.py <gpu> <redraw>"""
import sys, os, json, copy, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ["ARCS_SERVER_DEV"] = f"cuda:{sys.argv[1]}"; import phys6 as P
W = P.W; C = P.C; H = P.H; rep = int(sys.argv[2]); O = f"{H}/out/contention_replay"; os.makedirs(O, exist_ok=True); X = P.M["experiments"]["cifar_cost"]; S = P.setup_of("cifar_cost"); devs = S["devices"]; BO = ("pi5", "pi4", "pi3"); W.use_cifar()
jobs = {ep: [] for ep in range(4)}
for ep in range(4):
    for arm in ("proxy", "proxy_at_nominal"):
        for L in json.load(open(f"{H}/out/phys/physical_cifar_cost_{arm}_ep{ep}.json"))["log"]:
            sel = {devs[i % 5]: i for i, p in L["selected"]}; nb = sum(d in sel for d in BO)
            for d in ("pi5", "pi4"):
                if d in sel and L["completions"].get(str(sel[d])) is not None: jobs[ep].append((nb - 1, L["completions"][str(sel[d])] - L["predicted"][str(sel[d])]))
fit = lambda eps: float(sum(x * y for e in eps for x, y in jobs[e]) / sum(x * x for e in eps for x, y in jobs[e]))
for ep, seed in enumerate(X["episode_seeds"]):
    aw = fit([ep]); am = fit([e for e in range(4) if e != ep])
    for arm in ("nominal", "measured", "measured_term"):
        out = f"{O}/{arm}_ep{ep}_r{rep}.json"
        if os.path.exists(out): continue
        tab = P.phys_table(X["setup"]); ctl, extra = C.make("proxy@nominal" if arm == "nominal" else "proxy", seed); env = P.make_env(S, seed, tab, X["regime"], extra); P.patch_traces(env, S, P.schedule(S, seed)); ctl.reset(env.observe()); env.seed = seed + 100000 * rep
        base = env.completion; env._cont = 0.0; env.completion = lambda i, p, t=None: base(i, p, t) + (env._cont if devs[i % 5] in BO else 0.0)
        tab2 = copy.deepcopy(env.tab)
        for d in BO: tab2["tiers"][d]["fixed_s"] += 2.0 * am
        att = late = 0; pd = {d: [0, 0] for d in devs}
        while not env.done:
            obs = env.observe()
            if arm == "measured_term": obs["table"] = tab2
            act, _ = W.check(obs, ctl.act(obs)); nb = sum(1 for i, p in act if devs[i % 5] in BO); env._cont = aw * max(nb - 1, 0); rec = env.step(act); F = {tuple(x) for x in rec["failed"]}
            for i, p in act: att += 1; late += (i, p) in F; pd[devs[i % 5]][0] += 1; pd[devs[i % 5]][1] += (i, p) in F
        s = env.summary(); json.dump(dict(auc=s["auc"], attempts=att, late=late, per_device=pd, rounds=s["rounds"], a_world=aw, a_model=am, ep=ep, rep=rep, arm=arm), open(out, "w")); print(arm, ep, rep, "TAA %.4f miss %d/%d a_world %.2f a_model %.2f" % (s["auc"], late, att, aw, am), flush=True)
