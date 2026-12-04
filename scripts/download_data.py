#!/usr/bin/env python3
"""Download the audited data release; TVLA needs only the primary group."""
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--output-dir", type=Path, required=True)
p.add_argument("--group", choices=["primary", "all"], default="primary")
p.add_argument("--revision", default="ef8f46b9fc7c09604e6d9f66b801b4437955ecc7")
args = p.parse_args()
patterns = ["README.md", "restore_dataset.py", "release_manifest.json", "SHA256SUMS", "release_status.json",
            "archives/primary/**", "archives/primary_sidecars.tar.gz", "archives/training_metadata.tar.gz"]
snapshot_download("kkk2026/360UAV-ETrack", repo_type="dataset", revision=args.revision,
                  local_dir=args.output_dir, allow_patterns=patterns if args.group == "primary" else None)
print("Downloaded. Restore into a new data root with:")
print(f"python {args.output_dir / 'restore_dataset.py'} --download-dir {args.output_dir} --output-dir /your/new/data_root --group {args.group}")
