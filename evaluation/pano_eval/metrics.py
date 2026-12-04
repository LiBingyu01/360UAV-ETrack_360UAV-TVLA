from __future__ import annotations

import math
import statistics
from typing import Any, Iterable


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    ratio = position - lower
    return ordered[lower] * (1.0 - ratio) + ordered[upper] * ratio


def _point_distance(a: dict[str, float], b: dict[str, float]) -> float:
    return math.sqrt(sum((float(a[key]) - float(b[key])) ** 2 for key in "xyz"))


def evaluate_episode(
    records: Iterable[dict[str, Any]], scenario: dict[str, Any]
) -> dict[str, Any]:
    rows = list(records)
    expected_frames = int(scenario["max_observation_frames"])
    tolerance = int(scenario["invalid_tolerance_frames"])
    assert tolerance == 15
    distance_range = scenario.get("valid_distance_m", {"min": 0.0, "max": math.inf})
    distance_max_profile = scenario.get("valid_distance_max_profile_m", [])
    desired_distance = scenario.get("desired_distance_m")

    invalid_streak = 0
    fatal_frame = None
    valid_before_failure = 0
    distance_errors: list[float] = []
    inference_latencies: list[float] = []
    gt_errors: list[float] = []
    collisions = 0

    for index, row in enumerate(rows):
        distance = float(row["target_distance_m"])
        visible = bool(row.get("erp_visible", False))
        correct = bool(row.get("correct_target", True))
        frame_max_distance = (
            float(distance_max_profile[min(index, len(distance_max_profile) - 1)])
            if distance_max_profile
            else float(distance_range["max"])
        )
        in_range = float(distance_range["min"]) <= distance <= frame_max_distance
        collision = bool(row.get("collision", False))
        collisions = max(
            collisions, int(row.get("collision_count", int(collision)))
        )
        valid = visible and in_range
        if fatal_frame is None:
            if valid:
                valid_before_failure += 1
                invalid_streak = 0
            else:
                invalid_streak += 1
                if invalid_streak >= tolerance:
                    fatal_frame = index
        if desired_distance is not None:
            distance_errors.append(abs(distance - float(desired_distance)))
        latency = row.get("inference_latency_s")
        if latency is not None:
            inference_latencies.append(float(latency))
        if row.get("tracker_position") and row.get("gt_tracker_position"):
            gt_errors.append(
                _point_distance(row["tracker_position"], row["gt_tracker_position"])
            )

    completed = len(rows) >= expected_frames
    success = fatal_frame is None and completed
    effective_horizon = min(len(rows), expected_frames)
    return {
        "scenario_id": scenario["scenario_id"],
        "map": scenario["map"],
        "weather_id": scenario["weather_id"],
        "task_id": scenario["task_id"],
        "target_kind": scenario["target_kind"],
        "success": success,
        "sr": float(success),
        "atf": valid_before_failure,
        "survival_frames": fatal_frame if fatal_frame is not None else effective_horizon,
        "tracking_rate": (
            valid_before_failure / expected_frames if expected_frames else 0.0
        ),
        "fatal_frame": fatal_frame,
        "frames_recorded": len(rows),
        "expected_frames": expected_frames,
        "collision_count": collisions,
        "distance_mae_m": _mean(distance_errors),
        "distance_p95_m": _percentile(distance_errors, 0.95),
        "expert_ade_m": _mean(gt_errors),
        "expert_fde_m": gt_errors[-1] if gt_errors else None,
        "latency_mean_s": _mean(inference_latencies),
        "latency_p95_s": _percentile(inference_latencies, 0.95),
    }


def macro_average(rows: list[dict[str, Any]], metric: str) -> float | None:
    values = [float(row[metric]) for row in rows if row.get(metric) is not None]
    return _mean(values)
