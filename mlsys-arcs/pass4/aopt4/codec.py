"""Wire encodings of a model update (dict name -> float32 tensor). Standalone: torch + numpy only (also deployed to the boards).
Profiles are TRANSPORT encodings only. Local arithmetic is FP32 everywhere; nothing here is low-precision training.
  FP32  raw little-endian float32
  INT8  per-tensor symmetric 8-bit:  q = clip(round(x / s), -127, 127), s = max|x| / 127      (1 byte / value + 4-byte scale / tensor)
  INT4  per-tensor symmetric 4-bit:  q = clip(round(x / s), -7, 7),     s = max|x| / 7, two values packed per byte
Frame = 8-byte big-endian header length + JSON header (profile, tensor names/shapes, scales, body length, sha256) + body."""
import hashlib, json, struct
import numpy as np, torch

PROFILES = ("FP32", "INT8", "INT4")
LEVELS = {"INT8": 127, "INT4": 7}


def quantize(t, profile):
    """Returns (integer tensor, scale) for INT8/INT4."""
    lv = LEVELS[profile]; peak = float(t.abs().max()); s = peak / lv if peak > 0 else 1.0
    return torch.clamp(torch.round(t / s), -lv, lv).to(torch.int8), s


def roundtrip(t, profile):
    """Numerical effect of encode+decode on one tensor (used by the simulator; tested equal to the real decode)."""
    if profile == "FP32": return t.clone()
    q, s = quantize(t, profile); return q.to(torch.float32) * np.float32(s)


def encode(update, profile, meta=None):
    names = sorted(update); body = []; scales = []
    for n in names:
        t = update[n].detach().to("cpu", torch.float32).contiguous()
        if profile == "FP32": body.append(t.numpy().tobytes())
        else:
            q, s = quantize(t, profile); scales.append(s); a = q.numpy().reshape(-1)
            if profile == "INT8": body.append(a.tobytes())
            else:
                u = (a.astype(np.int16) + 8).astype(np.uint8)          # 1..15
                if len(u) % 2: u = np.append(u, np.uint8(8))
                body.append(((u[0::2] << 4) | u[1::2]).tobytes())
    body = b"".join(body)
    head = dict(profile=profile, names=names, shapes=[list(update[n].shape) for n in names], scales=scales, body_bytes=len(body), sha256=hashlib.sha256(body).hexdigest(), meta=meta or {})
    h = json.dumps(head, separators=(",", ":")).encode(); return struct.pack("!Q", len(h)) + h + body


def decode(frame):
    """Validates length and checksum, returns (header, update)."""
    n = struct.unpack("!Q", frame[:8])[0]; head = json.loads(frame[8:8 + n]); body = frame[8 + n:]
    if len(body) != head["body_bytes"] or hashlib.sha256(body).hexdigest() != head["sha256"]: raise ValueError("corrupt frame")
    out = {}; off = 0; p = head["profile"]
    for i, (name, shape) in enumerate(zip(head["names"], head["shapes"])):
        k = int(np.prod(shape))
        if p == "FP32": out[name] = torch.from_numpy(np.frombuffer(body, np.float32, k, off).copy()).reshape(shape); off += 4 * k
        elif p == "INT8": out[name] = torch.from_numpy(np.frombuffer(body, np.int8, k, off).astype(np.float32)).reshape(shape) * np.float32(head["scales"][i]); off += k
        else:
            nb = (k + 1) // 2; u = np.frombuffer(body, np.uint8, nb, off); v = np.empty(2 * nb, np.int16); v[0::2] = u >> 4; v[1::2] = u & 15
            out[name] = torch.from_numpy((v[:k] - 8).astype(np.float32)).reshape(shape) * np.float32(head["scales"][i]); off += nb
    return head, out


def read_frame(stream):
    def rd(k):
        buf = b""
        while len(buf) < k:
            c = stream.read(k - len(buf))
            if not c: raise EOFError("stream closed")
            buf += c
        return buf
    h = rd(8); n = struct.unpack("!Q", h)[0]; hj = rd(n); bl = json.loads(hj)["body_bytes"]; return h + hj + rd(bl)
