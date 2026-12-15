"""POST HOC physical checks requested during the pass-6 queue (not preregistered; phys6.py and the frozen manifest are not modified: extra setups are
injected in memory). Usage: posthoc_phys.py calibrate <setup> | physical|replay <experiment> <arm> <episode> | resnet_jobs <tag>
Setups: gov_perf / gov_ond = controlled Fashion-MNIST setup under the 'performance' / 'ondemand' governor (governor check);
        quiet_fm = controlled setup with NO replay job running on the server (replay-interference check; the caller must make sure of that).
Experiments: ond_cost (cost contrast, ctl_cost seeds 0-5, ondemand), quiet_cost / quiet_signal / quiet_skew (same seeds and arms as the ctl_* experiments)."""
import sys, os, json, time, copy, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import phys6 as P
M = P.M; S = M["setups"]; X = M["experiments"]
S["gov_perf"] = copy.deepcopy(S["ctl_fm"]); S["gov_ond"] = dict(copy.deepcopy(S["ctl_fm"]), governor="ondemand"); S["quiet_fm"] = copy.deepcopy(S["ctl_fm"])
X["ond_cost"] = dict(X["ctl_cost"], setup="gov_ond", episode_seeds=X["ctl_cost"]["episode_seeds"][:6])
for k in ("cost", "signal", "skew"): X[f"quiet_{k}"] = dict(X[f"ctl_{k}"], setup="quiet_fm")
# replay-interference check without the Pi 3B+ (it stopped answering): 4 devices; 'np3_quiet' = no replay job on the server, 'np3_load' = four background
# replay jobs CONFINED to cores 0,1,4,5 and the second GPU, exactly as the replay stages were confined during the pass-6 queue
for nm in ("np3_quiet", "np3_load"): S[nm] = dict(copy.deepcopy(S["ctl_fm"]), devices=["ws_gpu", "ws_cpu", "pi5", "pi4"]); X[f"{nm}_cost"] = dict(X["ctl_cost"], setup=nm, episode_seeds=X["ctl_cost"]["episode_seeds"][:8])
import subprocess, signal
def confined_load(setup):
    if not setup.endswith("_load"): return []
    pr = [subprocess.Popen(["nice", "-n", "10", "taskset", "-c", "0,1,4,5", P.PY, f"{P.H}/aopt6/bgload.py", "1"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for _ in range(4)]; time.sleep(25); return pr
def stop(pr):
    for q in pr: q.send_signal(signal.SIGTERM)
if sys.argv[1] == "calibrate": bg = confined_load(sys.argv[2]); P.calibrate(sys.argv[2]); stop(bg)
elif sys.argv[1] == "resnet_jobs":
    """Three real 5-step ResNet-18 jobs per Pi (first discarded) at 8 Mbit/s under the current governor: train time only."""
    P.W.use_cifar(); Sx = S["prof_cifarp"]; tab = P.W.cost_table(); env = P.make_env(Sx, 1, tab, "cifarp_ordinary"); frame = P.codec.encode({k: v.cpu() for k, v in env.P.items()}, "FP32"); out = {}
    for d in ("pi5", "pi4", "pi3"):
        L = P.Link(d, Sx, True); L.init(env, Sx["devices"]); di = Sx["devices"].index(d); cl = [c for c in range(env.N) if c % 5 == di]; P.B.shape(d, 8.0, quiet=True); tr = []; comp = []
        for j in range(3):
            t0 = time.perf_counter(); L.start(j, cl[j], "INT4", 7, frame, t0); L.thread.join(); h, _ = P.codec.decode(L.res["frame"])
            if j: tr.append(h["meta"]["train_s"]); comp.append(L.res["completion"])
        L.close(); P.B.shape(d, None, quiet=True); out[d] = dict(train_s=float(np.mean(tr)), completion_s=float(np.mean(comp)), governor=P.B.governor(d)); print(d, out[d], flush=True)
    json.dump(out, open(f"{P.H}/out/resnet_jobs_{sys.argv[2]}.json", "w"), indent=1); P.B.log(f"post hoc: 3 ResNet-18 jobs per Pi at 8 Mbit/s under governor tag {sys.argv[2]}; tbf removed")
else:
    bg = confined_load(X[sys.argv[2]]["setup"]) if sys.argv[1] == "physical" else []
    try: P.run(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
    finally: stop(bg)
