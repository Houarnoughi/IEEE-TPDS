"""Physical profiling endpoint. Runs the local FL workload (MLP 784-256-128-10, 50 SGD steps, batch 32, FP32 arithmetic) on this device,
encodes the trained update with the requested transport profile and writes the frame to stdout. Persistent: one job per stdin line
"<profile> <rep>". Synthetic inputs of the real shape (the dataset is not on the boards); timings are of real training and encoding."""
import sys, time, resource, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn as nn, torch.nn.functional as F, codec
dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"; STEPS, BATCH = 50, 32
def make(): return nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10)).to(dev)
torch.manual_seed(0); X = torch.randn(1600, 784, device=dev); Y = torch.randint(0, 10, (1600,), device=dev)
def job(profile, rep):
    torch.manual_seed(rep); m = make(); g0 = {k: v.detach().clone() for k, v in m.state_dict().items()}; opt = torch.optim.SGD(m.parameters(), lr=0.05); t0 = time.perf_counter()
    for i in range(STEPS):
        b = slice(i * BATCH, (i + 1) * BATCH); loss = F.cross_entropy(m(X[b]), Y[b]); opt.zero_grad(); loss.backward(); opt.step()
    if dev.startswith("cuda"): torch.cuda.synchronize()
    upd = {k: (v.detach() - g0[k]).cpu() for k, v in m.state_dict().items()}; t1 = time.perf_counter()
    frame = codec.encode(upd, profile, dict(rep=rep, train_s=t1 - t0, device=dev, threads=torch.get_num_threads(), rss_peak_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                                           cuda_peak_mb=(torch.cuda.max_memory_allocated() / 2 ** 20 if dev.startswith("cuda") else 0.0)))
    t2 = time.perf_counter(); tail = ("%.6f\n" % (t2 - t1)).encode()          # encode time is sent after the frame, as a fixed-format line
    sys.stdout.buffer.write(frame + tail); sys.stdout.buffer.flush()
job("FP32", -1) if False else None
sys.stdout.buffer.write(b"READY\n"); sys.stdout.buffer.flush()
for line in sys.stdin:
    p = line.split()
    if not p: continue
    if p[0] == "quit": break
    job(p[0], int(p[1]))
