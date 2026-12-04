#!/usr/bin/env python3
"""Download only the selected released checkpoint and its runtime assets."""
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download

MODELS = ["pi0", "pi05", "pi0_ft", "pi05_ft", "temporal_bc", "dvat_bc", "fastwam"]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--model", choices=[*MODELS, "all"], default="pi05")
p.add_argument("--output-dir", type=Path, default=Path("weights"))
p.add_argument("--revision", default="v1.0.2-20261204")
args = p.parse_args()
patterns = ["README.md", "release_manifest.json", "SHA256SUMS", "model_index.json", "LICENSES.md"]
for model in MODELS if args.model == "all" else [args.model]:
    prefix = model if model in ("pi0", "pi05") else "baselines/" + model
    patterns.append(prefix + "/**")
    if model in ("pi0", "pi05", "pi0_ft", "pi05_ft"):
        patterns.append("assets/paligemma_tokenizer.model")
    if model == "fastwam":
        patterns.append("assets/umt5-xxl/**")
snapshot_download("kkk2026/360UAV-TVLA", repo_type="model", revision=args.revision,
                  local_dir=args.output_dir, allow_patterns=patterns)
print(args.output_dir.resolve())
