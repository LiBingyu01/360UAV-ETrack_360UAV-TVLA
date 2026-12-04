#!/usr/bin/env python3
"""Reproduce the fixed 2,048-sample validation selection MAE for OpenPI models."""
from pathlib import Path
import argparse
import json
import sys
import hashlib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from tvla.policy import Policy
from panouav_e.dataset import PanoUAVEpisodeDataset, policy_observation

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--data-root", type=Path, required=True)
p.add_argument("--weights-root", type=Path, required=True)
p.add_argument("--variant", choices=["pi0", "pi05", "pi0_ft", "pi05_ft"], default="pi05")
p.add_argument("--samples", type=int, default=2048)
p.add_argument("--output", type=Path, default=Path("outputs/validation.json"))
args = p.parse_args()
manifest = args.data_root / "data/panouav_e/val.jsonl"
expected = "aa5ad98637188b4eed971d81fca902336bb15b1a662bea9cc5b5cc61bd590eb0"
if hashlib.sha256(manifest.read_bytes()).hexdigest() != expected:
    raise ValueError("Validation manifest differs from the paper checkpoints")
if args.samples < 1:
    p.error("--samples must be positive")
dataset = PanoUAVEpisodeDataset(manifest, root=args.data_root, action_horizon=10,
                              history_length=3, include_reference_image=True)
policy = Policy(args.weights_root, args.variant)
total = np.zeros(3, dtype=np.float64)
count = 0
for n, index in enumerate(np.linspace(0, len(dataset)-1, args.samples, dtype=int)):
    sample = dataset[int(index)]
    prediction = policy.predict([policy_observation(sample)])[0]
    valid = sample["action_mask"]
    total += np.abs(prediction - sample["actions"])[valid].sum(axis=0)
    count += int(valid.sum())
    if (n+1) % 128 == 0:
        print(f"{n+1}/{args.samples}", flush=True)
score = float((total / count).mean())
selected = float(policy.selection["MAE_XYZ"])
result = dict(variant=args.variant, samples=args.samples, valid_future_points=count,
              MAE_XYZ_mps=score, selected_MAE_XYZ_mps=selected,
              comparable_to_selection=args.samples == 2048,
              passed_selection_tolerance=bool(np.isclose(score, selected, rtol=.002, atol=.0001))
              if args.samples == 2048 else None,
              metric="validation action MAE; not paper 150-scenario online ATF/SR or offline ADE")
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
if args.samples == 2048 and not result["passed_selection_tolerance"]:
    raise SystemExit("Validation differs from the selected checkpoint")
