"""Physical FL client process for pass 4 (one per device, hosting several logical clients). Loads the shared training images once; each episode sends the
logical clients' sample indices and (possibly defective) labels. Protocol on stdin/stdout:
  "init <nbytes>\n" + npz bytes (idx_<c>, y_<c> per logical client)   -> "OK\n"
  "job <round> <client> <profile> <seed> <model_frame_bytes>\n" + FP32 frame of the global model
       -> codec frame of the update (meta: train_s, loss, client, round) + a line with the encode time
Real local training: CNN (same function as the simulator), 30 SGD steps, batch 32, lr 0.05, FP32 arithmetic."""
import sys, os, io, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn.functional as F, codec
dev = sys.argv[2] if len(sys.argv) > 2 else "cpu"; D = np.load(sys.argv[1]); XU = D["x"]; MU, SD = float(D["mu"]), float(D["sd"]); shards = {}
def fwd(P, x):
    z = F.max_pool2d(torch.relu(F.conv2d(x.reshape(-1, 1, 28, 28), P["c1w"], P["c1b"], padding=1)), 2); z = F.max_pool2d(torch.relu(F.conv2d(z, P["c2w"], P["c2b"], padding=1)), 2)
    return torch.relu(z.reshape(len(x), 1568) @ P["f1w"].T + P["f1b"]) @ P["f2w"].T + P["f2b"]
def rd(n):
    buf = b""
    while len(buf) < n:
        c = sys.stdin.buffer.read(n - len(buf))
        if not c: raise EOFError
        buf += c
    return buf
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
    P = {k: v.to(dev).clone().requires_grad_(True) for k, v in g.items()}; X, Y = shards[cl]; gen = torch.Generator().manual_seed(seed * 1000003 + rnd * 1009 + cl); idx = torch.randint(len(Y), (30, 32), generator=gen).to(dev); tot = 0.0
    for s in range(30):
        loss = F.cross_entropy(fwd(P, X[idx[s]]), Y[idx[s]]); gr = torch.autograd.grad(loss, list(P.values()))
        with torch.no_grad():
            for p, g_ in zip(P.values(), gr): p -= 0.05 * g_
        tot += float(loss)
    if dev.startswith("cuda"): torch.cuda.synchronize()
    upd = {k: (P[k].detach().cpu() - g[k]) for k in g}; t1 = time.perf_counter(); frame = codec.encode(upd, prof, dict(round=rnd, client=cl, train_s=t1 - t0, loss=tot / 30)); t2 = time.perf_counter()
    sys.stdout.buffer.write(frame + ("%.6f\n" % (t2 - t1)).encode()); sys.stdout.buffer.flush()
