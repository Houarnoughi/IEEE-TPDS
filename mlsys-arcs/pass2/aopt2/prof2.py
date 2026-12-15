"""Physical profiling endpoint, pass 2. Workloads: 'mlp' (784-256-128-10, 50 SGD steps) and 'cnn' (2 conv + 2 fc, 105,866 parameters,
30 SGD steps), batch 32, FP32 arithmetic. One job per stdin line "<model> <profile> <rep>": train, encode the update, write the frame."""
import sys, time, resource, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn as nn, torch.nn.functional as F, codec
dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"; STEPS = {"mlp": 50, "cnn": 30}; BATCH = 32
def make(m):
    if m == "mlp": return nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10)).to(dev)
    return nn.Sequential(nn.Unflatten(1, (1, 28, 28)), nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(1568, 64), nn.ReLU(), nn.Linear(64, 10)).to(dev)
torch.manual_seed(0); X = torch.randn(1600, 784, device=dev); Y = torch.randint(0, 10, (1600,), device=dev)
def job(model, profile, rep):
    torch.manual_seed(rep); m = make(model); g0 = {k: v.detach().clone() for k, v in m.state_dict().items()}; opt = torch.optim.SGD(m.parameters(), lr=0.05); t0 = time.perf_counter()
    for i in range(STEPS[model]):
        b = slice(i * BATCH, (i + 1) * BATCH); loss = F.cross_entropy(m(X[b]), Y[b]); opt.zero_grad(); loss.backward(); opt.step()
    if dev.startswith("cuda"): torch.cuda.synchronize()
    upd = {k: (v.detach() - g0[k]).cpu() for k, v in m.state_dict().items()}; t1 = time.perf_counter()
    frame = codec.encode(upd, profile, dict(rep=rep, model=model, train_s=t1 - t0, device=dev, threads=torch.get_num_threads(), rss_peak_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0))
    t2 = time.perf_counter(); sys.stdout.buffer.write(frame + ("%.6f\n" % (t2 - t1)).encode()); sys.stdout.buffer.flush()
sys.stdout.buffer.write(b"READY\n"); sys.stdout.buffer.flush()
for line in sys.stdin:
    p = line.split()
    if not p: continue
    if p[0] == "quit": break
    job(p[0], p[1], int(p[2]))
