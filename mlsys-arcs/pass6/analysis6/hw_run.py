"""Preregistered hardware runs of 2026-11-26/27 (user decision): fills the addendum from the SELECT_v1 freeze, runs the replay predictions,
FREEZES the addendum (SHA-256) and only then runs the device episodes with the sealed runner aopt6_v6/phys6.py; restores and verifies the boards.
  hw_run.py D    Oort vs learned signal vs loss rule on the pass-6 small-model setup (ctl_fm), 80% label noise, 12 pairs, every arm at the
                 constrained margin of the measured estimator from SELECT_v1_cnn.json
  hw_run.py E    upgraded loaded ResNet-18 check (setup tight_d105_s2: injected background load), 8 pairs, 3 arms: measured, benchmark-scaled,
                 profile + EWMA, each at its constrained margin from SELECT_v1_resnet.json; waits for run D to release the boards
Templates below are the preregistration text; only the fields marked FROM_FREEZE and the predictions are filled in after the freeze."""
import sys, os, json, time, hashlib, subprocess, datetime, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); V = "aopt6_v6"; PY = os.path.expanduser("~/research/arcs-opt/.venv/bin/python"); sys.path.insert(0, f"{H}/{V}"); from lib6 import ci
from scipy.stats import t as Td, nct
which = sys.argv[1]; LOG = f"{H}/logs/hw{which}.log"; f4 = lambda a: a.replace("+", "-").replace(":", "_").replace("@", "_at_"); sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
def log(m):
    open(LOG, "a").write(f"{datetime.datetime.now().astimezone().isoformat(timespec='seconds')} {m}\n")
def blog(m): open(f"{H}/board_changes.log", "a").write(f"{datetime.datetime.now().astimezone().isoformat(timespec='seconds')} {m}\n")
def sel_margin(S, fam):
    a = S["selected"][fam]["constrained"]; return (int(a.split(":")[2]), a) if a else (5, None)
if which == "D":
    while not os.path.exists(f"{H}/manifests/SELECT_v1_cnn.sha256"): time.sleep(60)
    S = json.load(open(f"{H}/manifests/SELECT_v1_cnn.json")); m, src = sel_margin(S, "margin_meas"); EXP = "sig_tuned"; N = 12; seeds = list(range(20501, 20513)); ARMS = [f"M{m}-oort:c0.95:b10", f"M{m}-lcval+div", f"M{m}-rule:excl:2.0+div"]; NM = ["oort", "learned", "rule"]; setup = "ctl_fm"; regime = "quality80"; MF = f"{H}/manifests/PHYSICAL_addendum_D_sig_tuned.json"
    T = dict(id="PHYSICAL_addendum_D_sig_tuned", title="Oort against the learned signal and the loss rule on the devices, at the constrained margin (addendum to PHYSICAL_v1)", requested_by="user, 2026-11-26",
             design="Small model (Fashion-MNIST CNN), setup ctl_fm of PHYSICAL_v1 unchanged (five devices, one client per device per round, all three uplinks shaped, governor performance, server-host clients pinned, no background load), regime quality80 (one third of the clients with 80% random labels), 12 new seeds, three arms per seed in rotating order.",
             arms={"oort": "the Oort port with its safeguards, setting chosen on development seeds in pass 6 (cut-off 0.95, participation cap 10)", "learned": "the pass-4 learned signal with the coverage step (lcval+div)", "rule": "the loss rule with the coverage step (rule:excl:2.0+div)"},
             margin_FROM_FREEZE=dict(margin_pct=m, source="manifests/SELECT_v1_cnn.json: selected.margin_meas.constrained = " + str(src) + (" (no setting satisfied the constraints: the frozen 5% margin is used)" if src is None else ""), select_sha256=open(f"{H}/manifests/SELECT_v1_cnn.sha256").read().split()[0], how="every arm runs with the measured estimator's deadline scaled by (1 - margin): arm prefix M<pct>-"),
             endpoints=dict(primary=["TAA difference learned minus Oort, paired over the 12 seeds, 95% Student-t interval", "TAA difference loss rule minus Oort, same analysis"], holm="Holm over the two primary tests", verdict="a signal HELPS beyond Oort if the mean difference is at least 1.0 pp and the interval is above zero (the paper's rule)", secondary=["learned minus loss rule", "miss rates, share of defective clients among accepted updates, final accuracy, mean of the 3 worst classes", "agreement with replay for each contrast: same sign and replay mean inside the device interval"]),
             context="In replay (held-out, 5% margin) the learned signal gained +2.47 pp and the loss rule +1.64 pp over Oort pooled over ten regimes, and +1.1 / -1.0 pp in this regime; pass-6 devices (5% margin, 12 pairs): learned minus naive +8.16 pp, rule minus naive +5.06 pp. Oort has not been run on the devices before.")
else:
    while not (os.path.exists(f"{H}/manifests/SELECT_v1_resnet.sha256") and os.path.exists(f"{H}/logs/hwD_done")): time.sleep(60)
    S = json.load(open(f"{H}/manifests/SELECT_v1_resnet.json")); ch = json.load(open(f"{H}/out/est_choice.json")); mm, sm = sel_margin(S, "margin_meas"); mb, sb = sel_margin(S, "margin_bench"); mp, sp = sel_margin(S, "margin_pewma")
    EXP = "tight3"; N = 8; seeds = list(range(20601, 20609)); ARMS = [f"est:meas:{mm}", f"est:bench:{mb}", f"est:pewma:{mp}:{ch['pewma']['options']}"]; NM = ["measured", "benchmark", "profile_ewma"]; setup = "tight_d105_s2"; regime = "cifarp_ordinary"; MF = f"{H}/manifests/PHYSICAL_addendum_E_tight3.json"
    T = dict(id="PHYSICAL_addendum_E_tight3", title="Upgraded loaded ResNet-18 hardware check: measured, benchmark-scaled and profile + EWMA estimators at their constrained margins (addendum to PHYSICAL_tight_v1)", requested_by="user, 2026-11-25/26", lower_confidence="the margins come from three ResNet-18 development seeds (SELECT_v1_resnet.json marks the constrained choice as lower confidence)",
             design="ResNet-18 on CIFAR-10, setup tight_d105_s2 of PHYSICAL_tight_v1 unchanged (deadline 105 s, all three uplinks shaped around 4 Mbit/s, background load on the boards from the replay's load process at the calibrated levels 0/1/2/4 busy-loop processes), 8 new seeds, three arms per seed in rotating order.",
             arms={"measured": "profiled cost table with per-round load and bandwidth observation and forecast", "benchmark": "one-time per-device benchmark scaled by the operation count, median bandwidth, no observation", "profile_ewma": "profiled estimate times an exponential average (weight 0.7) of the client's observed/predicted ratio; a late upload is observed as 1.5 x deadline; no load observation"},
             margins_FROM_FREEZE=dict(measured=mm, benchmark=mb, profile_ewma=mp, source={"measured": sm, "benchmark": sb, "profile_ewma": sp}, select_sha256=open(f"{H}/manifests/SELECT_v1_resnet.sha256").read().split()[0], note="a source of None means that no setting satisfied the constraints and the 5% margin is used"),
             load="aopt6/arcsopt_hog.py busy-loop processes (100% duty cycle, no memory), as in PHYSICAL_tight_v1. stress-ng was requested, but it is installed on the RPi 3B+ only and cannot be installed on the other boards without root rights; one mechanism is used on all three boards.",
             logging="per round and board: CPU temperature, ARM clock, throttle flags, cpu0 frequency, 1- and 5-minute load average, available memory, swap in use (read at the start of the round); rounds are never discarded; no cooling is added",
             endpoints=dict(primary=["miss-rate difference measured minus benchmark (paired by seed, per-episode miss rates, 95% Student-t interval)", "miss-rate difference measured minus profile + EWMA, same analysis"], holm="Holm over the two primary tests", secondary=["TAA differences for the same two contrasts (95% t intervals)", "profile + EWMA minus benchmark", "final accuracy and mean of the 3 worst classes per arm", "agreement with replay per arm: replay miss rate (with busy carry-over, see predictions) inside the 95% t interval of the device per-episode miss rates"]),
             known="PHYSICAL_tight_v1 and addendum A (5 pairs each, 5% margin for measured, 20% for the benchmark): measured 3.5% misses, benchmark 11.1%, nominal 10.7%. The frozen replay over-predicted the misses of arms that keep selecting the RPi 3B+ because it frees a late client at the deadline; replay with busy carry-over (post hoc option) matched. Both predictions are frozen below; the one WITH busy carry-over is the reference for the agreement endpoint.")
T["experiments"] = {EXP: dict(setup=setup, regime=regime, arms=ARMS, episode_seeds=seeds, primary="see endpoints")}
T.update(order="per pair the three arms in rotating order: pair k starts with arm (k mod 3)", conditions="replay jobs confined to cores 0,1,4,5 and GPU 1; governor performance; power_save on; runner aopt6_v6/phys6.py with per-round records and telemetry", failure_rule="partial records kept; at most one retry in the run, only if all boards answer; otherwise stop and report the pairs completed", after="background loads stopped and checked (run E), tc and governor restored from board_state_orig and verified, power_save read; logged in board_changes.log")
json.dump(dict(id=T["id"] + "_DRAFT_FOR_PREDICTIONS", experiments=T["experiments"]), open(MF, "w"), indent=1); log(f"filled from the freeze: arms {ARMS}")
# ---- replay predictions (before the freeze of the addendum, before any device episode)
def replay(arm, ep, busy=False):
    out = f"{H}/out/phys/replay_{EXP}_{f4(arm)}_ep{ep}{'_busy' if busy else ''}.json"
    for k in range(4):
        if os.path.exists(out): return out
        subprocess.run(["taskset", "-c", "2,3,6,7", PY, f"{H}/{V}/phys6.py", "replay", EXP, arm, str(ep)], env=dict(os.environ, ARCS_SERVER_DEV="cuda:0", **({"ARCS_BUSY": "1"} if busy else {})), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(5 if os.path.exists(out) else 60)
    assert os.path.exists(out), out; return out
from concurrent.futures import ThreadPoolExecutor
jobs = [(a, e, b) for b in ((False, True) if which == "E" else (False,)) for e in range(N) for a in ARMS]
with ThreadPoolExecutor(3) as ex: list(ex.map(lambda j: replay(*j), jobs))
def stats(kind, arm, busy=False):
    J = [json.load(open(f"{H}/out/phys/{kind}_{EXP}_{f4(arm)}_ep{e}{'_busy' if busy else ''}.json")) for e in range(N)]; return np.array([100 * j["auc"] for j in J]), np.array([100 * j["failures"] / max(1, j["failures"] + j["successes"]) for j in J])
pred = {}
for busy in ((False, True) if which == "E" else (False,)):
    st = {n: stats("replay", a, busy) for n, a in zip(NM, ARMS)}; p = dict(taa={n: float(v[0].mean()) for n, v in st.items()}, miss_pct={n: float(v[1].mean()) for n, v in st.items()})
    for a, b in ((NM[1], NM[0]), (NM[2], NM[0]), (NM[1], NM[2])) if which == "D" else ((NM[0], NM[1]), (NM[0], NM[2]), (NM[2], NM[1])):
        for k, idx in (("taa", 0), ("miss", 1)):
            d = st[a][idx] - st[b][idx]; m_, lo, hi, sd, n_, pv = ci(d); pw = float(1 - nct.cdf(Td.ppf(0.975, N - 1), N - 1, abs(m_) / sd * np.sqrt(N))) if sd > 0 else None; p[f"{a}-{b}|{k}"] = dict(mean=float(m_), lo=float(lo), hi=float(hi), sd=float(sd), power=pw)
    pred["with_busy_carry_over" if busy else "frozen_replay"] = p
PRIM = [f"{NM[1]}-{NM[0]}|taa", f"{NM[2]}-{NM[0]}|taa"] if which == "D" else [f"{NM[0]}-{NM[1]}|miss", f"{NM[0]}-{NM[2]}|miss"]; PW = {}; LOW = []
def power(m_, sd, alpha): return float(1 - nct.cdf(Td.ppf(1 - alpha / 2, N - 1), N - 1, abs(m_) / sd * np.sqrt(N))) if sd > 0 else None
for pk, p in pred.items():
    for e in PRIM:
        q = dict(predicted_mean=p[e]["mean"], predicted_sd_of_paired_difference=p[e]["sd"], pairs=N, power_alpha_0_05=power(p[e]["mean"], p[e]["sd"], 0.05), power_alpha_0_025_holm_first_step=power(p[e]["mean"], p[e]["sd"], 0.025)); PW[f"{pk}|{e}"] = q
        if q["power_alpha_0_05"] is None or q["power_alpha_0_05"] < 0.6: LOW.append(f"{pk}|{e}")
T["primary_endpoint_power"] = dict(method="two-sided paired t test with the planned number of pairs; effect and standard deviation of the paired difference taken from the replay prediction on the same seeds (noncentral t). The devices may have a different standard deviation than replay, so this is a planning value, not a guarantee.", values=PW, below_0_6=LOW,
    statement=("Power is below 0.6 for: " + "; ".join(LOW) + ". By the user's decision (2026-11-26) the plan is NOT changed: the run keeps its number of pairs, and a non-significant result on such an endpoint is reported as inconclusive, not as evidence of no effect.") if LOW else "All primary endpoints have predicted power of at least 0.6 at alpha 0.05.")
log("POWER: " + json.dumps(T["primary_endpoint_power"]["values"]) + " | below 0.6: " + str(LOW))
T["frozen_predictions"] = pred; T["frozen_at"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds"); T["code_sha256"] = {f: sha(f"{H}/{f}") for f in (f"{V}/phys6.py", f"{V}/controllers6.py", f"{V}/world6.py", f"{V}/estimators6.py", f"{V}/board.py", f"out/phys_cal_{setup}.json") if os.path.exists(f"{H}/{f}")}
json.dump(T, open(MF, "w"), indent=1); h = sha(MF); open(MF.replace(".json", ".sha256"), "w").write(f"{h}  manifests/{os.path.basename(MF)}\n"); log(f"FROZEN {os.path.basename(MF)} sha256 {h}"); log("predictions: " + json.dumps(pred)[:1500])
# ---- device episodes
blog(f"START hardware run {which} ({os.path.basename(MF)} frozen, sha {h[:16]}): governor performance, per-round tbf shaping" + (", per-round background busy-loop load" if which == "E" else "") + f", {3 * N} episodes with aopt6_v6/phys6.py; boards restored and verified at the end (logs/hw{which}.log)")
subprocess.run([PY, f"{H}/{V}/board.py", "performance"], stdout=open(LOG, "a"), stderr=subprocess.STDOUT); time.sleep(10); retries = 0; ok = True
def alive(): return all(subprocess.run(["ping", "-c", "2", "-W", "3", h_], stdout=subprocess.DEVNULL).returncode == 0 for h_ in ("pi5", "pi4", "pi3"))
for ep in range(N):
    for j in range(3):
        if not ok: break
        arm = ARMS[(j + ep) % 3]; out = f"{H}/out/phys/physical_{EXP}_{f4(arm)}_ep{ep}.json"
        if os.path.exists(out): continue
        log(f"start physical {EXP} {arm} {ep}"); r = subprocess.run([PY, f"{H}/{V}/phys6.py", "physical", EXP, arm, str(ep)], capture_output=True, text=True); log((r.stdout.strip().split("\n") or [""])[-1][:200])
        if not os.path.exists(out):
            log(f"FAILED: {arm} {ep}: " + r.stderr.strip()[-300:])
            if retries >= 1 or not alive(): log("stop (retry budget used or a board does not answer)"); ok = False; break
            retries = 1; time.sleep(60); log(f"retry (the only one) {arm} {ep}"); r = subprocess.run([PY, f"{H}/{V}/phys6.py", "physical", EXP, arm, str(ep)], capture_output=True, text=True); log((r.stdout.strip().split("\n") or [""])[-1][:200])
            if not os.path.exists(out): log("FAILED again: stop"); ok = False
log(f"queue ended (ok={ok}); restoring boards")
if which == "E":
    for h_ in ("pi5", "pi4", "pi3"): r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", f"{h_}@{h_}", "[ -e ~/arcsopt_pass6/hog.pid ] && kill -- -$(cat ~/arcsopt_pass6/hog.pid) 2>/dev/null; rm -f ~/arcsopt_pass6/hog.pid; echo hog processes left: $(ps -eo args | grep -c '[a]rcsopt_hog.py')"], capture_output=True, text=True); log(f"{h_} {r.stdout.strip()}")
r = subprocess.run([PY, f"{H}/{V}/restore_verify.py", "pi5", "pi4", "pi3"], capture_output=True, text=True); open(LOG, "a").write(r.stdout); okv = r.stdout.count("qdisc match True | governor match True")
for h_ in ("pi5", "pi4", "pi3"): r2 = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", f"{h_}@{h_}", "/usr/sbin/iw dev wlan0 get power_save"], capture_output=True, text=True); log(f"{h_} {r2.stdout.strip()}")
blog(f"END hardware run {which}: episodes ok={ok}; restore_verify: {okv} of 3 boards match (qdisc, governor); details in logs/hw{which}.log"); open(f"{H}/logs/hw{which}_done", "w").write(datetime.datetime.now().isoformat())
