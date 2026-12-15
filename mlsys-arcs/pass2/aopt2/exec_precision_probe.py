"""Execution-precision probe: does a bfloat16 autocast path actually execute the CNN workload on this CPU, with bf16 activations, and at what cost?"""
import time, json, torch, torch.nn as nn, torch.nn.functional as F
m = nn.Sequential(nn.Unflatten(1, (1, 28, 28)), nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(1568, 64), nn.ReLU(), nn.Linear(64, 10))
X = torch.randn(960, 784); Y = torch.randint(0, 10, (960,)); out = {}
for mode in ("fp32", "bf16_autocast"):
    try:
        torch.manual_seed(0); net = type(m)(*[type(l)(*([l.in_channels, l.out_channels, 3] if isinstance(l, nn.Conv2d) else [l.in_features, l.out_features] if isinstance(l, nn.Linear) else [1, (1, 28, 28)] if isinstance(l, nn.Unflatten) else [2] if isinstance(l, nn.MaxPool2d) else []), **({"padding": 1} if isinstance(l, nn.Conv2d) else {})) for l in m])
        opt = torch.optim.SGD(net.parameters(), lr=0.05); dts = set(); t0 = time.perf_counter()
        for i in range(30):
            b = slice(i * 32, (i + 1) * 32)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=(mode != "fp32")):
                h = net[:4](X[b]); dts.add(str(h.dtype)); loss = F.cross_entropy(net[4:](h).float(), Y[b])
            opt.zero_grad(); loss.backward(); opt.step()
        out[mode] = dict(seconds=time.perf_counter() - t0, activation_dtypes=sorted(dts), final_loss=float(loss), ok=True)
    except Exception as e:
        out[mode] = dict(ok=False, error=repr(e)[:160])
print(json.dumps(out))
