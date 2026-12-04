#!/usr/bin/env python3
"""Download the original public weights used for initialization or direct evaluation."""
import argparse
import json
from pathlib import Path

catalog = json.loads((Path(__file__).resolve().parents[1] / "upstream_models.json").read_text())
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--model", choices=sorted(catalog))
p.add_argument("--output-dir", type=Path)
p.add_argument("--list", action="store_true")
args = p.parse_args()
if args.list:
    print(json.dumps(catalog, indent=2))
    raise SystemExit(0)
if args.model is None or args.output_dir is None:
    p.error("provide --model and --output-dir, or use --list")
entry = catalog[args.model]
args.output_dir.mkdir(parents=True, exist_ok=True)
if entry["kind"] == "hf":
    from huggingface_hub import snapshot_download
    snapshot_download(entry["repo"], revision=entry.get("revision", "main"),
                      local_dir=args.output_dir, allow_patterns=entry.get("allow_patterns"))
elif entry["kind"] == "gcs":
    import gcsfs
    fs = gcsfs.GCSFileSystem(token="anon")
    prefix = entry["source"].removeprefix("gs://").rstrip("/")
    for remote in fs.find(prefix):
        relative = remote.removeprefix(prefix + "/")
        target = args.output_dir / relative
        if not target.resolve().is_relative_to(args.output_dir.resolve()):
            raise ValueError("Unexpected upstream path")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.stat().st_size == fs.info(remote)["size"]:
            continue
        fs.get_file(remote, str(target))
else:
    raise ValueError("Unsupported source type")
(args.output_dir / "DOWNLOAD_SOURCE.json").write_text(json.dumps(entry, indent=2) + "\n")
print(args.output_dir.resolve())
