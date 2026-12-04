# PanoUAV-E adaptation
"""PanoUAV-E adaptation: statistics fitted exclusively to Train XYZ in m/s."""
import json
from pathlib import Path
import numpy as np


class ActionNormalizer:
    def __init__(self, stats, mode="zscore", clip=False):
        if isinstance(stats, (str, Path)):
            stats = json.loads(Path(stats).read_text())
        if stats.get("split") != "train" or stats.get("units") != "m/s":
            raise ValueError("Require Train statistics with m/s units")
        if stats.get("coordinate_frame") != "initial_heading_body_xyz_up":
            raise ValueError("Incorrect statistics coordinate frame")
        self.stats, self.mode, self.clip = stats, mode, clip
        values = stats["actions"]
        if mode == "zscore":
            self.center = np.asarray(values["mean"], dtype=np.float64)
            self.scale = np.maximum(np.asarray(values["std"], dtype=np.float64), 1e-6)
        elif mode in ("quantile", "minmax"):
            lo, hi = ("q01", "q99") if mode == "quantile" else ("min", "max")
            lo, hi = np.asarray(values[lo]), np.asarray(values[hi])
            self.center, self.scale = (lo+hi)/2, np.maximum((hi-lo)/2, 1e-6)
        else:
            raise ValueError(f"Unknown normalization: {mode}")
        if self.center.shape != (3,) or self.scale.shape != (3,):
            raise ValueError("Statistics must have exactly XYZ channels")
        if not np.isfinite(self.center).all() or not np.isfinite(self.scale).all():
            raise ValueError("Nonfinite statistics")

    def normalize(self, actions):
        value = self._check(actions)
        value = (value-self.center)/self.scale
        if self.clip:
            if self.mode == "zscore":
                raise ValueError("zscore clipping needs explicit physical bounds")
            value = np.clip(value, -1, 1)
        return value.astype(np.float32)

    def denormalize(self, actions):
        return (self._check(actions)*self.scale+self.center).astype(np.float32)

    @staticmethod
    def _check(value):
        value = np.asarray(value)
        if value.shape[-1:] != (3,) or not np.isfinite(value).all():
            raise ValueError("Actions must be finite [..., 3] XYZ")
        return value


def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or len(values) == 0:
        raise ValueError("Statistics require nonempty [N,3]")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite statistics input")
    return {"mean": values.mean(0).tolist(), "std": values.std(0).tolist(),
            "min": values.min(0).tolist(), "max": values.max(0).tolist(),
            "q01": np.quantile(values, .01, axis=0).tolist(),
            "q99": np.quantile(values, .99, axis=0).tolist()}

