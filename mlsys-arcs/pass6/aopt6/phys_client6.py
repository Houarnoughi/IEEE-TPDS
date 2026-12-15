"""Physical FL client process for pass 6 (one per device, hosting several logical clients). Standalone: torch, numpy, codec.py, nets6.py.
Usage: phys_client6.py <base.npz> <device> <model: cnn|resnet18> <steps> <lr>
Protocol on stdin/stdout (as pass 4):  "init <nbytes>\n" + npz (idx_<c>, y_<c>) -> "OK\n";
  "job <round> <client> <profile> <seed> <model_frame_bytes>\n" + FP32 frame of the global model -> codec frame of the update (meta: train_s, loss, client, round) + encode-time line.
Real local training with plain SGD (no momentum), batch 32, FP32 arithmetic."""
import sys, os, io, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn.functional as F, codec, nets6
D = np.load(sys.argv[1]); dev = sys.argv[2]; MODEL = sys.argv[3]; STEPS = int(sys.argv[4]); LR = float(sys.argv[5]); XU = D["x"]; MU, SD = float(D["mu"]), float(D["sd"]); shards = {}
def fwd(P, x):
    if MODEL != "cnn": return nets6.forward(MODEL, {k: v[None] for k, v in P.items()}, x[None])[0]
    z = F.max_pool2d(torch.relu(F.conv2d(x.reshape(-1, 1, 28, 28), P["c1w"], P["c1b"], padding=1)), 2); z = F.max_pool2d(torch.relu(F.conv2d(z, P["c2w"], P["c2b"], padding=1)), 2)
    return torch.relu(z.reshape(len(x), 1568) @ P["f1w"].T + P["f1b"]) @ P["f2w"].T + P["f2b"]
def rd(n):
    buf = bytearray()
    while len(buf) < n:
        c = sys.stdin.buffer.read(n - len(buf))
        if not c: raise EOFError
        buf += c
    return bytes(buf)
sys.stdout.buffer.write(b"READY\n"); sys.stdout.buffer.flush()
while True:
    line = sys.stdin.buffer.readline()
    if not line or line.startswith(b"quit"): break
    if line.startswith(b"init"):
        Z = np.load(io.BytesIO(rd(int(line.split()[1])))); shards = {}
        for k in Z.files:
            if k.startswith("idx_"): c = int(k[4:]); shards[c] = (torch.from_numpy((XU[Z[k]].astype(np.float32) / 255.0 - MU) / SD).to(dev), torch.from_numpy(Z[f"y_{c}"].astype(np.int64)).to(dev))
        sys.stdout.buffer.write(b"OK\n"); sys.stdout.buffer.flush(); continue
    _, rnd, cl, prof, seed, nb = line.split(); rnd, cl, seed, nb = int(rnd), int(cl), int(seed), int(nb); prof = prof.decode(); head, g = codec.decode(rd(nb)); t0 = time.perf_counter()
    P = {k: v.to(dev).clone().requires_grad_(True) for k, v in g.items()}; X, Y = shards[cl]; gen = torch.Generator().manual_seed(seed * 1000003 + rnd * 1009 + cl); idx = torch.randint(len(Y), (STEPS, 32), generator=gen).to(dev); tot = 0.0
    for s in range(STEPS):
        loss = F.cross_entropy(fwd(P, X[idx[s]]), Y[idx[s]]); gr = torch.autograd.grad(loss, list(P.values()))
        with torch.no_grad():
            for p, g_ in zip(P.values(), gr): p -= LR * g_
        tot += float(loss.detach())
    if dev.startswith("cuda"): torch.cuda.synchronize()
    upd = {k: (P[k].detach().cpu() - g[k]) for k in g}; t1 = time.perf_counter(); frame = codec.encode(upd, prof, dict(round=rnd, client=cl, train_s=t1 - t0, loss=tot / STEPS)); t2 = time.perf_counter()
    sys.stdout.buffer.write(frame + ("%.6f\n" % (t2 - t1)).encode()); sys.stdout.buffer.flush()
