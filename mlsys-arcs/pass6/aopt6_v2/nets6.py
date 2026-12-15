"""Replica-batched functional networks for pass 6 (standalone: torch only; also deployed to the boards, where S = 1).
All tensors carry a leading replica dimension S (one replica per simulated client), convolutions run as grouped convolutions, so S clients train
in one pass exactly as in passes 2-5. Normalisation is GroupNorm (2 groups), not BatchNorm, so that FedAvg has no running statistics to average.
  resnet18   CIFAR-style ResNet-18: 3x3 stem, stages (64,128,256,512) x 2 basic blocks, global average pool, 10-way linear layer 'f2w','f2b'
  resnet8    same layout with stages (16,32,64) x 1 block (small reference used in development timing only)
The final linear layer is named f2w/f2b as in the pass-2 CNN, because the server-side label-distribution inference of pass 4 reads these names."""
import math, torch
F = torch.nn.functional
ARCH = {"resnet18": dict(widths=(64, 128, 256, 512), blocks=2), "resnet8": dict(widths=(16, 32, 64), blocks=1)}
def shapes(model):
    a = ARCH[model]; w0 = a["widths"][0]; S = {"stem.w": (w0, 3, 3, 3), "stem.g": (w0,), "stem.b": (w0,)}; cin = w0
    for si, w in enumerate(a["widths"]):
        for bi in range(a["blocks"]):
            p = f"s{si}b{bi}."; S[p + "c1"] = (w, cin, 3, 3); S[p + "g1"] = (w,); S[p + "b1"] = (w,); S[p + "c2"] = (w, w, 3, 3); S[p + "g2"] = (w,); S[p + "b2"] = (w,)
            if cin != w: S[p + "sc"] = (w, cin, 1, 1); S[p + "sg"] = (w,); S[p + "sb"] = (w,)
            cin = w
    S["f2w"] = (10, cin); S["f2b"] = (10,); return S
def n_params(model): return sum(math.prod(s) for s in shapes(model).values())
def init(model, seed, device):
    g = torch.Generator().manual_seed(1000 + seed); P = {}
    for k, s in shapes(model).items():
        if len(s) > 1: fan = math.prod(s[1:]); P[k] = (torch.randn(s, generator=g) * math.sqrt(2.0 / fan)).to(device)
        else: P[k] = (torch.ones(s) if k.split(".")[-1].startswith("g") or k.endswith(("g1", "g2", "sg")) else torch.zeros(s)).to(device)
    for k in P:                                    # zero-init the last GroupNorm scale of every block (stabilises training without BatchNorm)
        if k.endswith("g2"): P[k].zero_()
    return P
def _conv(z, w, S, stride=1):
    o, i, k = w.shape[1], w.shape[2], w.shape[3]; return F.conv2d(z, w.reshape(S * o, i, k, k), None, stride=stride, padding=k // 2, groups=S)
def _gn(z, g, b, S): return F.group_norm(z, S * 2, g.reshape(-1), b.reshape(-1))
def forward(model, P, x, chunk=1024):
    """P: dict name -> (S, ...). x: (S, B, 3072) normalised images. Returns logits (S, B, 10). Large evaluation batches are processed in chunks
    of at most `chunk` images over all replicas (GroupNorm is per sample, so chunking does not change the result)."""
    if x.shape[0] * x.shape[1] > chunk:
        step = max(1, chunk // x.shape[0]); return torch.cat([_forward(model, P, x[:, j:j + step]) for j in range(0, x.shape[1], step)], 1)
    return _forward(model, P, x)
def _forward(model, P, x):
    a = ARCH[model]; S, B = x.shape[0], x.shape[1]; z = x.reshape(S, B, 3, 32, 32).transpose(0, 1).reshape(B, S * 3, 32, 32); z = torch.relu(_gn(_conv(z, P["stem.w"], S), P["stem.g"], P["stem.b"], S)); cin = a["widths"][0]
    for si, w in enumerate(a["widths"]):
        for bi in range(a["blocks"]):
            p = f"s{si}b{bi}."; st = 2 if (bi == 0 and si > 0) else 1; h = torch.relu(_gn(_conv(z, P[p + "c1"], S, st), P[p + "g1"], P[p + "b1"], S)); h = _gn(_conv(h, P[p + "c2"], S), P[p + "g2"], P[p + "b2"], S)
            sc = _gn(_conv(z, P[p + "sc"], S, st), P[p + "sg"], P[p + "sb"], S) if (p + "sc") in P else z; z = torch.relu(h + sc); cin = w
    z = z.mean((2, 3)).reshape(B, S, cin).transpose(0, 1); return torch.baddbmm(P["f2b"][:, None, :], z, P["f2w"].transpose(1, 2))


# ---------------------------------------------------------------------------------------------------------------------------------------------
# resnet18p: the torchvision ResNet-18 (ImageNet-pretrained weights, file resnet18-f37072fd.pth) fine-tuned on CIFAR-10. Images are upsampled
# from 32x32 to 64x64. BatchNorm layers are FROZEN at their pretrained statistics and folded into fixed per-channel scale/shift constants that are
# not trained and not uploaded; the trainable (and uploaded) parameters are all convolution weights and a new 10-way linear layer: 11.17 M values.
_PRE = {}
def _pre():
    if not _PRE:
        import os, numpy as np
        z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "resnet18p_init.npz")); _PRE.update({k: torch.from_numpy(z[k]) for k in z.files})
    return _PRE
def make_pretrained_file(pth, out):
    """One-off conversion of the torchvision state dict into conv weights ('w:<name>') and folded BatchNorm constants ('a:<name>', 'b:<name>')."""
    import numpy as np
    sd = {k: v.detach() for k, v in torch.load(pth, map_location="cpu", weights_only=True).items()}; o = {}
    def bn(src, dst): a = sd[src + ".weight"] / torch.sqrt(sd[src + ".running_var"] + 1e-5); o["a:" + dst] = a.numpy(); o["b:" + dst] = (sd[src + ".bias"] - sd[src + ".running_mean"] * a).numpy()
    o["w:conv1"] = sd["conv1.weight"].numpy(); bn("bn1", "conv1")
    for l in range(1, 5):
        for b in range(2):
            p = f"layer{l}.{b}."; q = f"l{l}b{b}"; o["w:" + q + "c1"] = sd[p + "conv1.weight"].numpy(); bn(p + "bn1", q + "c1"); o["w:" + q + "c2"] = sd[p + "conv2.weight"].numpy(); bn(p + "bn2", q + "c2")
            if (p + "downsample.0.weight") in sd: o["w:" + q + "d"] = sd[p + "downsample.0.weight"].numpy(); bn(p + "downsample.1", q + "d")
    np.savez(out, **o)
ARCH["resnet18p"] = dict(pretrained=True)
_shapes_scratch, _init_scratch, _n_scratch = shapes, init, n_params
def shapes(model):
    if model != "resnet18p": return _shapes_scratch(model)
    S = {k[2:]: tuple(v.shape) for k, v in _pre().items() if k.startswith("w:")}; S["f2w"] = (10, 512); S["f2b"] = (10,); return S
def n_params(model): return sum(math.prod(s) for s in shapes(model).values())
def init(model, seed, device):
    if model != "resnet18p": return _init_scratch(model, seed, device)
    g = torch.Generator().manual_seed(1000 + seed); P = {k[2:]: v.clone().to(device) for k, v in _pre().items() if k.startswith("w:")}; P["f2w"] = (torch.randn(10, 512, generator=g) * 0.01).to(device); P["f2b"] = torch.zeros(10, device=device); return P
_BUF = {}
def _aff(z, name, S):
    key = (name, S, z.device)
    if key not in _BUF: _BUF[key] = (_pre()["a:" + name].to(z.device).repeat(S).view(1, -1, 1, 1), _pre()["b:" + name].to(z.device).repeat(S).view(1, -1, 1, 1))
    a, b = _BUF[key]; return z * a + b
def _forward_pre(P, x):
    S, B = x.shape[0], x.shape[1]; z = x.reshape(S, B, 3, 32, 32).transpose(0, 1).reshape(B, S * 3, 32, 32); z = F.interpolate(z, size=(64, 64), mode="bilinear", align_corners=False)
    z = F.max_pool2d(torch.relu(_aff(_conv(z, P["conv1"], S, 2), "conv1", S)), 3, 2, 1)
    for l in range(1, 5):
        for b in range(2):
            q = f"l{l}b{b}"; st = 2 if (b == 0 and l > 1) else 1; h = torch.relu(_aff(_conv(z, P[q + "c1"], S, st), q + "c1", S)); h = _aff(_conv(h, P[q + "c2"], S), q + "c2", S)
            sc = _aff(_conv(z, P[q + "d"], S, st), q + "d", S) if (q + "d") in P else z; z = torch.relu(h + sc)
    z = z.mean((2, 3)).reshape(B, S, 512).transpose(0, 1); return torch.baddbmm(P["f2b"][:, None, :], z, P["f2w"].transpose(1, 2))
_forward_scratch = _forward
def _forward(model, P, x): return _forward_pre(P, x) if model == "resnet18p" else _forward_scratch(model, P, x)
