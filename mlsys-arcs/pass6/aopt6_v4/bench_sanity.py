"""POST HOC sanity check of the benchmark-scaled estimator. For 3 held-out episodes per workload run with the 'benchmark + 20% margin' arm:
(1) for every selected job: the completion time estimated by each estimator and the actual time, split into compute, upload and other;
(2) for every available (client, profile) candidate of every round: how often the feasibility verdict of the estimators differs, i.e. whether
the benchmark term can change a decision at all. Usage: bench_sanity.py <workload> <gpu>    workload: cnn | fem | n200k20 | resnet"""
import sys, os, json, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import world6 as W, controllers6 as C
REG = json.load(open(f"{W.HERE}/manifests/REGIMES_v1.json"))["regimes"]; wl = sys.argv[1]; dev = "cpu" if sys.argv[2] == "cpu" else f"cuda:{sys.argv[2]}"; reg, s0 = dict(cnn=("ordinary", 9800), fem=("fem_natural", 9800), n200k20=("n200k20_ordinary", 10000), resnet=("cifarp_ordinary", 10200))[wl]
if wl == "fem": W.use_femnist()
if wl == "resnet": W.use_cifar()
cfg = dict(REG[reg]); cfg.pop("target", None); jobs = []; cand = dict(n=0, nominal_ok=0, bench_ok=0, bench20_ok=0, measured_ok=0, nominal_ok_bench20_not=0, actual_ok=0, by_tier={})
for s in range(s0, s0 + 3):
    ctl, extra = C.make("proxy@bench20", s); env = W.Env(dict(cfg, **extra), s, s, "heldout", dev); ctl.reset(env.observe()); c = env.cfg; D = c["deadline_s"]; tab = env.tab; ref, scale = None, None
    while not env.done:
        obs = env.observe(); t = env.t
        if ref is None: C._p_success6(obs, 0, "INT4", "bench"); ref, scale = C._BENCH[c["model"]]
        def est(i, p):
            tier = env.tiers[i]; T = tab["tiers"][tier]; up_nom = 8.0 * tab["body_bytes"][p] / (c["bw_median"][tier] * 1e6); mu = obs["logbw_mu"][i]; bwf = math.exp(mu + c["bw_rho"] * (math.log(obs["bw_obs"][i]) - mu))
            m_c = T["train_s"] * obs["load_obs"][i]; m_o = T["encode_s"][p] + T["fixed_s"]; m_u = T["link_ratio"] * 8.0 * tab["frame_bytes"][p] / (bwf * 1e6)
            a_c = T["train_s"] * env.tr["load"][t, i] * env.tr["cnoise"][t, i]; a_o = T["encode_s"][p] + T["fixed_s"]; a_u = T["link_ratio"] * 8.0 * tab["frame_bytes"][p] / (env.tr["bw"][t, i] * 1e6)
            return dict(tier=tier, profile=p, nominal=up_nom, bench=ref[tier]["train_s"] * scale + up_nom, bench_compute=ref[tier]["train_s"] * scale, measured=m_c + m_o + m_u, measured_compute=m_c, measured_upload=m_u, actual=float(env.completion(i, p)), actual_compute=a_c, actual_upload=a_u, actual_other=a_o, upload_nominal=up_nom, load=float(env.tr["load"][t, i]), bw_ratio=float(env.tr["bw"][t, i] / c["bw_median"][tier]))
        for i in range(obs["N"]):
            if not W.feasible(obs, i): continue
            for p in W.PROF:
                e = est(i, p); pn = C.C3.p_success(obs, i, p, "simple"); pb = C.C3.p_success(obs, i, p, "bench"); pb2 = C.C3.p_success(obs, i, p, "bench20"); pm = C.C3.p_success(obs, i, p, "measured")
                assert (pb == 1.0) == (e["bench"] <= D) and (pb2 == 1.0) == (e["bench"] <= 0.8 * D) and (pn == 1.0) == (e["nominal"] <= D)          # the decoder's verdict equals the printed estimate
                if p == "INT4":
                    cand["n"] += 1; cand["nominal_ok"] += pn == 1.0; cand["bench_ok"] += pb == 1.0; cand["bench20_ok"] += pb2 == 1.0; cand["measured_ok"] += pm >= 0.5; cand["nominal_ok_bench20_not"] += pn == 1.0 and pb2 == 0.0; cand["actual_ok"] += e["actual"] <= D
                    bt = cand["by_tier"].setdefault(e["tier"], dict(n=0, bench20_ok=0, actual_ok=0, bench_est=0.0, actual=0.0)); bt["n"] += 1; bt["bench20_ok"] += pb2 == 1.0; bt["actual_ok"] += e["actual"] <= D; bt["bench_est"] += e["bench"]; bt["actual"] += e["actual"]
        act, _ = W.check(obs, ctl.act(obs))
        for i, p in act: jobs.append(dict(est(i, p), seed=s, round=int(t), client=int(i), deadline=D))
        env.step(act)
    print(wl, s, "done", flush=True)
json.dump(dict(workload=wl, regime=reg, deadline=D, scale=scale, jobs=jobs, candidates=cand), open(f"{W.HERE}/out/bench_sanity_{wl}.json", "w"), default=float)
