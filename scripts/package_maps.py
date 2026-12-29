"""Publish display coordinates and one small, contiguous set of waveforms."""
import hashlib
import json
import sys
from pathlib import Path

folder = Path(sys.argv[1])
data = Path("website/public/lenses/data")
manifest = json.loads((data / "manifest.json").read_text())
digest = hashlib.sha256()
for name, path in manifest["views"].items():
    view = json.loads((data / path).read_text())
    for method in ("tsne", "anchor"):
        blob = (folder / f"{name}-{method}.bin").read_bytes()
        assert len(blob) == manifest["count"] * 8
        target = data / (view["coordinates"] if method=="tsne" else f"maps/{name}-anchor.bin")
        target.write_bytes(blob)
        digest.update(blob)
wave = data / "waveforms"
spec = json.loads((wave / "manifest.json").read_text())
assert spec["count"] == manifest["count"] and spec["bins"] == 64
shards = {}
packed = bytearray()
for i in manifest["background"]:
    part, offset = divmod(i, spec["shard_size"])
    if part not in shards:
        shards[part] = (wave / f"{part}.bin").read_bytes()
    packed.extend(shards[part][offset*64:(offset+1)*64])
assert len(packed) == len(manifest["background"])*64
(wave / "background.bin").write_bytes(packed)
digest.update(packed)
manifest["map_version"] = digest.hexdigest()[:16]
manifest["map"] = "t-SNE or AnchorMap on 5,000 fixed tracks. Other tracks use eight-neighbour interpolation."
(data / "manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,separators=(",",":")))
