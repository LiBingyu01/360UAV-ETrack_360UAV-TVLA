from __future__ import annotations

import argparse
import json
import math
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any



def import_carla() -> Any:
    try:
        import carla
    except ImportError as error:
        raise RuntimeError("CARLA PythonAPI is required to apply tracker clearance") from error
    return carla


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _distance_xy(a: dict[str, float], b: dict[str, float]) -> float:
    return math.hypot(float(a["x"]) - float(b["x"]), float(a["y"]) - float(b["y"]))


def _dynamic_altitude_requirement(
    tracker_position: dict[str, float],
    actor_position: dict[str, float],
    actor_kind: str,
) -> float | None:
    horizontal_distance = _distance_xy(tracker_position, actor_position)
    safety_radius = 5.0 if actor_kind == "vehicle" else 3.5
    if horizontal_distance >= safety_radius:
        return None
    actor_clearance = 4.0 if actor_kind == "vehicle" else 3.0
    # Fade the vertical avoidance gently at the edge of the horizontal safety
    # circle, then keep full clearance near the actor centre.
    influence = max(0.0, min(1.0, (safety_radius - horizontal_distance) / 1.5))
    base = float(actor_position["z"]) + 1.0
    return base + influence * actor_clearance


def _rate_limited_upper_envelope(
    required: list[float], hz: float, climb_rate_mps: float, descent_rate_mps: float
) -> list[float]:
    values = list(required)
    climb_step = climb_rate_mps / hz
    descent_step = descent_rate_mps / hz
    # Work backwards so the route starts climbing before an obstacle.
    for index in range(len(values) - 2, -1, -1):
        values[index] = max(values[index], values[index + 1] - climb_step)
    # Work forwards so it does not drop immediately after clearing an object.
    for index in range(1, len(values)):
        values[index] = max(values[index], values[index - 1] - descent_step)
    return values


def apply_clearance(world: Any, scenario: dict[str, Any]) -> dict[str, Any]:
    carla = import_carla()
    tracker = scenario["reference_tracker_trajectory"]
    target = scenario["reference_target_trajectory"]
    distractors = scenario.get("distractor_replays", [])
    hz = float(scenario["observation_hz"])
    if not tracker:
        raise ValueError(f"empty tracker reference: {scenario['scenario_id']}")

    static_margin_m = 3.0
    required: list[float] = []
    static_lifts = 0
    dynamic_lifts = 0
    maximum_surface_z = -math.inf

    for frame, tracker_row in enumerate(tracker):
        position = tracker_row["position"]
        target_position = target[min(frame, len(target) - 1)]["position"]
        baseline = max(float(position["z"]), float(target_position["z"]) + 5.0)
        ray_start = carla.Location(
            x=float(position["x"]), y=float(position["y"]), z=max(150.0, baseline + 100.0)
        )
        hit = world.project_point(ray_start, carla.Vector3D(0.0, 0.0, -1.0), 300.0)
        frame_required = baseline
        if hit is not None:
            surface_z = float(hit.location.z)
            maximum_surface_z = max(maximum_surface_z, surface_z)
            static_required = surface_z + static_margin_m
            if static_required > frame_required + 0.05:
                static_lifts += 1
            frame_required = max(frame_required, static_required)

        actors: list[tuple[str, dict[str, float]]] = [
            (str(scenario["target_kind"]), target[min(frame, len(target) - 1)]["position"])
        ]
        for distractor in distractors:
            trajectory = distractor.get("trajectory", [])
            if trajectory:
                actors.append(
                    (
                        str(distractor.get("target_kind", "vehicle")),
                        trajectory[min(frame, len(trajectory) - 1)]["position"],
                    )
                )
        before_dynamic = frame_required
        for actor_kind, actor_position in actors:
            dynamic_required = _dynamic_altitude_requirement(position, actor_position, actor_kind)
            if dynamic_required is not None:
                frame_required = max(frame_required, dynamic_required)
        if frame_required > before_dynamic + 0.05:
            dynamic_lifts += 1
        required.append(frame_required)

    safe_z = _rate_limited_upper_envelope(
        required, hz=hz, climb_rate_mps=1.5, descent_rate_mps=1.2
    )
    original_z = [float(row["position"]["z"]) for row in tracker]
    for frame, row in enumerate(tracker):
        row["position"]["z"] = safe_z[frame]
        previous = safe_z[max(0, frame - 1)]
        row.setdefault("velocity", {})["z"] = (safe_z[frame] - previous) * hz

    scenario["tracker_spawn"]["z"] = safe_z[0]
    original_max_distance = float(scenario["valid_distance_m"]["max"])
    scenario["valid_distance_max_profile_m"] = [
        max(
            original_max_distance,
            math.sqrt(
                sum(
                    (
                        float(tracker_row["position"][axis])
                        - float(target[min(frame, len(target) - 1)]["position"][axis])
                    )
                    ** 2
                    for axis in "xyz"
                )
            )
            + 2.0,
        )
        for frame, tracker_row in enumerate(tracker)
    ]
    scenario["tracker_clearance"] = {
        "version": "terrain_dynamic_z_envelope_v1",
        "static_surface_margin_m": static_margin_m,
        "dynamic_vehicle_radius_m": 5.0,
        "dynamic_human_radius_m": 3.5,
        "maximum_climb_rate_mps": 1.5,
        "maximum_descent_rate_mps": 1.2,
        "static_lift_frames": static_lifts,
        "dynamic_lift_frames": dynamic_lifts,
        "maximum_surface_z_m": None if maximum_surface_z == -math.inf else maximum_surface_z,
        "maximum_altitude_m": max(safe_z),
        "maximum_added_altitude_m": max(
            safe - original for safe, original in zip(safe_z, original_z)
        ),
        "yaw_unchanged": True,
    }
    return scenario


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--scenario-id", action="append")
    parser.add_argument("--backup", type=Path)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = set(args.scenario_id or [])
    if selected:
        rows = [row for row in rows if row["scenario_id"] in selected]
        missing = selected - {row["scenario_id"] for row in rows}
        if missing:
            raise ValueError(f"unknown scenario ids: {sorted(missing)}")

    backup = args.backup
    if backup is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = args.scenarios.parent / f"{args.scenarios.name}_pre_clearance_{stamp}"
    backup.mkdir(parents=True, exist_ok=True)

    carla = import_carla()
    client = carla.Client(args.host, args.port)
    client.set_timeout(120.0)
    summaries = []
    current_map = None
    for index, row in enumerate(rows, 1):
        if row["map_asset"] != current_map:
            world = client.load_world(row["map_asset"])
            current_map = row["map_asset"]
        path = args.scenarios / f"{row['scenario_id']}.json"
        backup_path = backup / path.name
        if not backup_path.exists():
            shutil.copy2(path, backup_path)
        scenario = apply_clearance(world, _load(path))
        path.write_text(json.dumps(scenario, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        summaries.append({"scenario_id": row["scenario_id"], **scenario["tracker_clearance"]})
        print(json.dumps({"index": index, "total": len(rows), **summaries[-1]}, sort_keys=True), flush=True)

    report = {
        "updated": len(summaries),
        "backup": str(backup.resolve()),
        "scenarios": summaries,
    }
    (args.scenarios / "tracker_clearance_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"updated": len(summaries), "backup": str(backup.resolve())}, sort_keys=True))


if __name__ == "__main__":
    main()
