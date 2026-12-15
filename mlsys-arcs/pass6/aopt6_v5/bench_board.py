"""Times real local training steps of the candidate CIFAR models on one device (no data needed: random inputs). Usage: bench_board.py <model> <steps> <batch> [threads]"""
import sys, os, time, resource, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import nets6 as N
model, steps, batch = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
if len(sys.argv) > 4: torch.set_num_threads(int(sys.argv[4]))
P = {k: v[None].clone().requires_grad_(True) for k, v in N.init(model, 0, "cpu").items()}; g = torch.Generator().manual_seed(0); ts = []
for s in range(steps):
    x = torch.randn(1, batch, 3072, generator=g); y = torch.randint(0, 10, (batch,), generator=g); t0 = time.perf_counter(); l = torch.nn.functional.cross_entropy(N.forward(model, P, x)[0], y); gr = torch.autograd.grad(l, list(P.values()))
    with torch.no_grad():
        for p, g_ in zip(P.values(), gr): p -= 0.02 * g_
    ts.append(time.perf_counter() - t0)
print(f"{model} params {N.n_params(model)} batch {batch} threads {torch.get_num_threads()} step_s first {ts[0]:.2f} rest_mean {sum(ts[1:])/max(1,len(ts)-1):.2f} rss_peak_mb {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} torch {torch.__version__}", flush=True)
