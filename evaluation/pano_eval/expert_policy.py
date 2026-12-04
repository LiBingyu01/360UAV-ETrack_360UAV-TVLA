from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any


class ReferenceTrackerPolicy:
    """Follow private expert GT for environment-visualization videos only."""

    def __init__(self) -> None:
        path = os.environ.get("PANO_EXPERT_SCENARIO")
        if not path:
            raise ValueError("PANO_EXPERT_SCENARIO is required")
        self.scenario = json.loads(Path(path).read_text(encoding="utf-8"))
        self.reference = self.scenario["reference_tracker_trajectory"]
        self.hz = float(self.scenario["observation_hz"])
        self.yaw = math.radians(
            float(self.scenario["tracker_spawn"].get("yaw", 0.0))
        )

    def reset(self, scenario: dict[str, Any]) -> None:
        if scenario["scenario_id"] != self.scenario["scenario_id"]:
            raise ValueError("expert scenario does not match public scenario")

    def act(self, observation: dict[str, Any]) -> dict[str, float]:
        frame = min(int(observation["frame"]), len(self.reference) - 1)
        next_frame = min(frame + 1, len(self.reference) - 1)
        current = self.reference[frame]["position"]
        target = self.reference[next_frame]["position"]
        world_x = (float(target["x"]) - float(current["x"])) * self.hz
        world_y = (float(target["y"]) - float(current["y"])) * self.hz
        world_z = (float(target["z"]) - float(current["z"])) * self.hz
        cosine, sine = math.cos(self.yaw), math.sin(self.yaw)
        return {
            "vx": cosine * world_x + sine * world_y,
            "vy": -sine * world_x + cosine * world_y,
            "vz": world_z,
        }


def reference_tracker() -> ReferenceTrackerPolicy:
    return ReferenceTrackerPolicy()
