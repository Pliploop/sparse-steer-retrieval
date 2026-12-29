"""Offline display-only comparison. Run from repository root with anchormap==0.4.0."""
import argparse
import json
from pathlib import Path
import numpy as np
from anchormap import AnchorMap
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from scipy.spatial.distance import cdist
from sklearn.manifold import TSNE
from scipy.linalg import eigh

parser = argparse.ArgumentParser()
parser.add_argument("corpus", type=Path)
parser.add_argument("--out", type=Path, default=Path("logs/design"))
parser.add_argument("--export", type=int, help="Export both maps for view index in manifest order")
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
data = Path("website/public/lenses/data")
manifest = json.loads((data / "manifest.json").read_text())
ids = np.array(manifest["background"])
rng = np.random.default_rng(42)
held = rng.choice(np.setdiff1d(np.arange(manifest["count"]), ids), 512, replace=False)
i, j = rng.integers(len(ids), size=(2, 100000))

def tsne(x):
    # Same initialization and fit as concept_lab/layout.py, without per-axis scaling.
    xc = x - x.mean(0)
    _, axes = eigh(xc.T @ xc, subset_by_index=[x.shape[1]-2, x.shape[1]-1])
    axes = axes[:, ::-1].astype(np.float32)
    for col in axes.T:
        if col[np.argmax(abs(col))] < 0:
            col *= -1
    init = xc @ axes
    init = init / max(init[:, 0].std(), 1e-8) * 1e-4
    return TSNE(perplexity=30, max_iter=600, init=init, learning_rate="auto",
                random_state=42, method="barnes_hut", n_jobs=4).fit_transform(x)

def knn(a, b, skip=0):
    d = cdist(a, b, metric="sqeuclidean")
    return np.argsort(d, axis=1)[:, skip:skip+10]

def recall(a, b):
    return (a[:, :, None] == b[:, None, :]).any(2).mean()

def distances(x):
    return np.linalg.norm(x[i]-x[j], axis=1)

def export(name, method, vectors, x, y):
    # Each layout uses one scale. Keep the longest side within the density grid.
    y = y / np.max(abs(y)) * 1.42
    coords = np.empty((len(vectors), 2), dtype="<f4")
    for start in range(0, len(coords), 512):
        rows = vectors[start:start+512]
        d = np.maximum((rows**2).sum(1)[:,None] + (x**2).sum(1) - 2*rows@x.T, 0)
        ix = np.argpartition(d, 7, axis=1)[:,:8]
        weights = 1/np.maximum(np.take_along_axis(d, ix, axis=1),1e-5)
        projected = np.einsum('ijk,ij->ik',y[ix],weights)/weights.sum(1)[:,None]
        exact = d.min(1)<1e-5
        projected[exact] = y[d[exact].argmin(1)]
        coords[start:start+len(rows)] = projected
    coords[ids] = y
    assert np.isfinite(coords).all()
    coords.tofile(args.out / f"{name}-{method}.bin")

views = ("instrumentation-text", "genre-text", "mood-text", "full")
if args.export is not None:
    views = [list(manifest["views"])[args.export]]
for name in views:
    view = json.loads((data / manifest["views"][name]).read_text())
    if name == "full":
        corpus = np.load(args.corpus, allow_pickle=True)
        catalog = json.loads((data / "catalog.json").read_text())
        assert list(corpus["track_ids"]) == [r[0] for r in catalog["tracks"]]
        vectors = corpus["embeddings"].astype("f")
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
    else:
        vectors = np.fromfile(data / view["vectors"], "<f4").reshape(-1, view["dimensions"])
    x = vectors[ids]
    reference = None
    real = knn(x, x, 1)
    off = knn(vectors[held], x)
    weights = 1 / np.maximum(np.sum((vectors[held, None] - x[off[:, :8]])**2, axis=2), 1e-5)
    raw = distances(x)
    for method in ("tsne", "anchor"):
        y = tsne(x) if method == "tsne" else AnchorMap(device="cpu", random_state=42, n_jobs=4).fit_transform(x)
        y -= y.mean(0)
        y /= np.max(np.ptp(y, axis=0))
        assert np.isfinite(y).all()
        if reference is None:
            reference = y
        elif args.export is not None:
            # Orthogonal alignment avoids arbitrary rotation when comparing maps.
            u, _, vt = np.linalg.svd(y.T @ reference)
            y = y @ (u @ vt)
        if args.export is not None:
            export(name, method, vectors, x, y)
        np.save(args.out / f"{name}-{method}.npy", y)
        held_xy = np.einsum("ijk,ij->ik", y[off[:, :8]], weights) / weights.sum(1)[:,None]
        tree = cKDTree(y)
        sep, inds = tree.query(y, 11)
        print(json.dumps(dict(view=name, method=method, recall10=recall(real, inds[:, 1:]),
                              held10=recall(off, tree.query(held_xy, 10)[1]),
                              rho=spearmanr(raw, distances(y)).statistic,
                              crowded=(sep[:,1] < 4/700).mean(),
                              tail=float(np.max(abs(y))/np.percentile(abs(y),98)))), flush=True)
