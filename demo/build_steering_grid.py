"""Run from the repo root with SSR_CORPUS_DIR and SSR_CHECKPOINT set.
Use the same seeds and strengths as the original curated examples. Produce one
self-consistent score and retrieval list per step, including the SAE reconstruction at 0.
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from core import get_engine, INVERSION_METHOD
from gen_examples import POOL, retrieve_dedup

root = Path("website")
data = root / "public/lenses/data"
source = (root / "src/data/examples.js").read_text().split("export const EXAMPLES = ")[1]
examples = json.JSONDecoder().raw_decode(source.strip())[0]
catalog = json.loads((data / "catalog.json").read_text())
index = {row[0]: i for i, row in enumerate(catalog["tracks"])}
wave = data / "waveforms"
wm = json.loads((wave / "manifest.json").read_text())
assert wm["bins"] == 64 and wm["count"] == len(index)
torch.manual_seed(42)
engine = get_engine()
assert engine.track_ids == list(index)
prompts = {key: text for key, text, _ in POOL}
tracks, grids = {}, []

def register(tid):
    if tid not in tracks:
        meta = engine.meta[tid]
        shard, offset = divmod(index[tid], wm["shard_size"])
        with (wave / f"{shard}.bin").open("rb") as stream:
            stream.seek(offset*64)
            peaks = list(stream.read(64))
        assert len(peaks) == 64
        tracks[tid] = dict(title=meta["title"], artist=meta["artist"], peaks=peaks)
    return tid

for ex in examples:
    seed, prompt = ex["seed"], prompts[ex["id"]]
    ids = [tid for tid in index if all(engine.meta[tid][k] == seed[k] for k in ("title","artist","spotify"))]
    assert len(ids) == 1
    tid = register(ids[0])
    slider = engine._slider(prompt)
    steps, queries = [], []
    with torch.no_grad():
        target = F.normalize(engine.model.text_encoder([prompt]).flatten(), dim=0)
        for step in range(21):
            alpha = ex["alpha"] * step / 20
            query = slider.steer(engine.seed_embedding(tid), alpha).flatten()
            queries.append(query)
            score = float(F.cosine_similarity(query, target, dim=0))
            seen, picks = {seed["spotify"]}, []
            for track in retrieve_dedup(engine, slider, tid, alpha, k=12):
                if track["spotify"] in seen:
                    continue
                seen.add(track["spotify"])
                candidate = register(track["track_id"])
                check = float(query @ engine.gallery[index[candidate]])
                assert abs(check - track["affinity"]) < 1e-5
                picks.append(candidate)
                if len(picks) == 3:
                    break
            assert len(picks) == 3
            steps.append(dict(alpha=alpha, score=round(score, 5), results=picks))
        # A track can enter the top three from any slider position. Keep its
        # affinity at every step so we can show the change even on entry.
        candidates = sorted({key for s in steps for key in s["results"]})
        for s, query in zip(steps, queries):
            matches = {key: round(float(query @ engine.gallery[index[key]]), 6)
                       for key in candidates}
            scores = [matches[key] for key in s["results"]]
            assert all(a >= b - 1e-5 for a, b in zip(scores, scores[1:]))
            s["matches"] = matches
    print(prompt, steps[0]["score"], steps[-1]["score"], "old", ex["scores"][-1],
          "distinct lists", len({tuple(s["results"]) for s in steps}))
    grids.append(dict(seed=tid, prompt=prompt, steps=steps))
(root / "src/data/steering.json").write_text(json.dumps(
    dict(solver=INVERSION_METHOD, tracks=tracks, examples=grids), ensure_ascii=False, separators=(",",":"))+"\n")
