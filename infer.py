#!/usr/bin/env python3
"""Run the released checkpoint on an observation archive, without CARLA."""
import argparse
import json
from pathlib import Path
import time
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from tvla.policy import Policy, load_sample


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights-root", type=Path, required=True)
    p.add_argument("--variant", choices=["pi0", "pi05", "pi0_ft", "pi05_ft"], default="pi05")
    p.add_argument("--input", type=Path, default=Path(__file__).parent / "examples/observation.npz")
    p.add_argument("--output", type=Path, default=Path("outputs/prediction.json"))
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--repeat", type=int, default=3)
    args = p.parse_args()
    if args.repeat < 1:
        p.error("--repeat must be positive")
    sample = load_sample(args.input)
    start = time.perf_counter()
    policy = Policy(args.weights_root, args.variant, args.seed)
    loaded = time.perf_counter()
    first = policy.predict([sample])
    compiled = time.perf_counter()
    times = []
    for _ in range(args.repeat):
        t = time.perf_counter()
        prediction = policy.predict([sample])
        times.append(time.perf_counter() - t)
        np.testing.assert_array_equal(prediction, first)
    result = dict(variant=args.variant, checkpoint_step=policy.selection["step"], seed=args.seed,
                  shape=list(first.shape), units="m/s", coordinate_frame="initial_heading_body_xyz_up",
                  action_label_offset=1, action_interval_s=.1, velocities=first[0].tolist(),
                  execute_first_velocity=first[0, 0].tolist(),
                  load_s=loaded-start, first_call_including_compile_s=compiled-loaded,
                  warm_call_s=times, repeat_deterministic=True,
                  target_labels_used=False, target_head_executed=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
