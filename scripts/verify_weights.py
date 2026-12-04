#!/usr/bin/env python3
"""Verify the original checkpoint bytes and immutable sidecars."""
import argparse
import hashlib
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--weights-root", type=Path, required=True)
p.add_argument("--variant", choices=["pi0", "pi05", "pi0_ft", "pi05_ft", "temporal_bc", "dvat_bc", "fastwam", "all"], default="all")
args = p.parse_args()
manifest = json.loads((args.weights_root / "release_manifest.json").read_text())
count = 0
prefix = args.variant if args.variant in ("pi0", "pi05") else "baselines/" + args.variant
assets = ["assets/paligemma_tokenizer.model"] if args.variant in ("pi0", "pi05", "pi0_ft", "pi05_ft") else []
if args.variant == "fastwam":
    assets = ["assets/umt5-xxl/"]
for record in manifest["files"]:
    if args.variant != "all" and not (record["path"].startswith(prefix + "/") or any(record["path"].startswith(a) for a in assets)):
        continue
    path = args.weights_root / record["path"]
    if not path.resolve().is_relative_to(args.weights_root.resolve()):
        raise ValueError("Unsafe manifest path")
    if path.stat().st_size != record["bytes"]:
        raise ValueError(f"Size mismatch: {record['path']}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(data)
    if h.hexdigest() != record["sha256"]:
        raise ValueError(f"SHA256 mismatch: {record['path']}")
    count += 1
if count == 0:
    raise ValueError("No files matched the requested model in the release manifest")
print(json.dumps(dict(status="passed", files_verified=count, variant=args.variant)))
