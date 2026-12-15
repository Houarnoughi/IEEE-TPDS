"""Builds the FEMNIST-digits workload from the public parquet file (run with python -I; the file is untrusted input and only parsed).
Digits only (characters 0-9), so the 10-class CNN, the wire formats and the measured cost table of passes 2-4 apply unchanged. Clients = writers.
Writer split (fixed rng): 600 client writers (>= 80 digit images each); the next writers fill a 10,000-image development pool and a 10,000-image
test pool. No writer appears in more than one of the three sets."""
import io, os, sys, numpy as np, pyarrow.parquet as pq
from PIL import Image
H = os.path.expanduser("~/mlsys-arcs/pass5"); pf = pq.ParquetFile(f"{H}/data/femnist_raw/data/train-00000-of-00001.parquet"); X = []; Y = []; Wr = []
for b in pf.iter_batches(batch_size=20000, columns=["image", "writer_id", "character"]):
    ch = b.column("character").to_numpy(); wr = b.column("writer_id").to_pylist(); im = b.column("image").to_pylist()
    for j in np.flatnonzero(ch < 10):
        a = np.asarray(Image.open(io.BytesIO(im[j]["bytes"])).convert("L"), dtype=np.uint8); assert a.shape == (28, 28); X.append(a.reshape(784)); Y.append(int(ch[j])); Wr.append(wr[j])
X = np.stack(X); Y = np.array(Y, np.int64); names, widx = np.unique(np.array(Wr), return_inverse=True); cnt = np.bincount(widx); print("digit images", len(X), "writers", len(names), "per writer: median", int(np.median(cnt)), "min", cnt.min(), "max", cnt.max(), "mean pixel", X[:2000].mean() / 255)
rng = np.random.default_rng(20261124); order = rng.permutation(np.flatnonzero(cnt >= 80)); cl = order[:600]; rest = order[600:]
def pool(ws, n):
    idx = np.concatenate([np.flatnonzero(widx == w) for w in ws]); return rng.permutation(idx)[:n]
k = 0; dev_w = []; tot = 0
while tot < 10500: dev_w.append(rest[k]); tot += cnt[rest[k]]; k += 1
test_w = []; tot = 0
while tot < 10500: test_w.append(rest[k]); tot += cnt[rest[k]]; k += 1
assert not (set(cl) & set(dev_w)) and not (set(cl) & set(test_w)) and not (set(dev_w) & set(test_w)); di, ti = pool(dev_w, 10000), pool(test_w, 10000); ci = np.concatenate([np.flatnonzero(widx == w) for w in cl]); remap = {w: j for j, w in enumerate(cl)}
f = X[ci].astype(np.float32) / 255; np.savez_compressed(f"{H}/data/femnist_digits.npz", xtr=X[ci], ytr=Y[ci], wtr=np.array([remap[w] for w in widx[ci]], np.int32), xdev=X[di], ydev=Y[di], xtest=X[ti], ytest=Y[ti], mu=float(f.mean()), sd=float(f.std()), client_writers=names[cl], dev_writers=names[dev_w], test_writers=names[test_w])
print("client images", len(ci), "dev writers", len(dev_w), "test writers", len(test_w), "label share clients", np.round(np.bincount(Y[ci], minlength=10) / len(ci), 3))
