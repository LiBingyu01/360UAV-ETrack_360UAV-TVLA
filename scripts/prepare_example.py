#!/usr/bin/env python3
"""Export a real training/validation observation without privileged inputs."""
from pathlib import Path
import argparse
import json
import hashlib
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from panouav_e.dataset import PanoUAVEpisodeDataset, policy_observation

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--data-root", type=Path, required=True)
p.add_argument("--split", choices=["train", "val"], default="val")
p.add_argument("--index", type=int, default=20)
p.add_argument("--output", type=Path, default=Path("examples/observation.npz"))
args = p.parse_args()
manifest = args.data_root / "data/panouav_e" / (args.split + ".jsonl")
dataset = PanoUAVEpisodeDataset(manifest, root=args.data_root, action_horizon=10,
                              history_length=3, include_reference_image=True)
raw = dataset[args.index]
sample = policy_observation(raw)
sample.pop("initial_target", None)
args.output.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(args.output, **sample)
meta = dict(split=args.split, sample_index=args.index,
            manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
            keys=sorted(sample), sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
            source="360UAV-ETrack real recorded validation observation" if args.split == "val" else "360UAV-ETrack training observation",
            future_images=False, action_labels=False, target_trajectory_labels=False)
args.output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
print(json.dumps(meta))
