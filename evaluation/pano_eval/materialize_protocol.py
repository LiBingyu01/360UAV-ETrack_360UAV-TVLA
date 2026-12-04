from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

from .manifest import load_json, stable_seed
from .route_safety import WorldSafetyModel, plan_tracker_route
from .suite import load_manifest
from .tracker_reference import generate_tracker_reference


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
BLUEPRINT_POOLS = {
    "human": tuple(
        f"walker.pedestrian.{index:04d}"
        for index in (
            15, 19, 16, 17, 26, 18, 21, 20, 22, 24, 25, 27, 29, 28,
            41, 40, 33, 31, 34, 38, 35, 36, 37, 39, 42, 43, 44, 47, 46,
            30, 32,
        )
    ),
    "vehicle": (
        "vehicle.mini.cooper",
        "vehicle.lincoln.mkz",
        "vehicle.dodge.charger",
        "vehicle.nissan.patrol",
        "vehicle.sprinter.mercedes",
        "vehicle.fuso.mitsubishi",
        "vehicle.ue4.ford.mustang",
        "vehicle.ue4.ford.crown",
        "vehicle.ue4.bmw.grantourer",
        "vehicle.ue4.audi.tt",
        "vehicle.ue4.mercedes.ccc",
        "vehicle.ue4.chevrolet.impala",
    ),
    "uav": ("vehicle.pano_uav",),
}
SPEEDS = {"human": 1.6, "vehicle": 5.0, "uav": 3.5}
HEIGHTS = {"human": 1.05, "vehicle": 0.55, "uav": 7.0}
# CARLA walker capsules need a small lift above the navigation waypoint to
# avoid being rejected as intersecting the road. Their reference point remains
# the visual/GT center at HEIGHTS["human"].
WALKER_SPAWN_LIFT = 0.20
DISTANCES = {"human": 5.0, "vehicle": 8.0, "uav": 9.0}
DISTRACTOR_TASKS = {"A3", "B3"}
_SIDEWALK_START_CACHE: dict[
    tuple[int, str], list[tuple[Any, dict[str, float]]]
] = {}
_DRIVING_WAYPOINT_CACHE: dict[tuple[int, str], list[Any]] = {}


def appearance_blueprint(kind: str, appearance_seed: int, offset: int = 0) -> str:
    pool = BLUEPRINT_POOLS[kind]
    return pool[(int(appearance_seed) + int(offset)) % len(pool)]


def _carla() -> Any:
    try:
        import carla
    except ImportError as error:
        raise RuntimeError("CARLA PythonAPI is required to materialize maps") from error
    return carla


def _xyz(location: Any, z_offset: float = 0.0) -> dict[str, float]:
    return {
        "x": float(location.x),
        "y": float(location.y),
        "z": float(location.z) + z_offset,
    }


def _distance(a: dict[str, float], b: dict[str, float]) -> float:
    return math.sqrt(sum((b[key] - a[key]) ** 2 for key in "xyz"))


def _road_polyline(
    world: Any,
    seed: int,
    minimum_length: float,
    start_index: int | None = None,
) -> list[dict[str, float]]:
    randomizer = random.Random(seed)
    spawn_points = world.get_map().get_spawn_points()
    if not spawn_points:
        raise RuntimeError(f"{world.get_map().name} has no spawn points")
    start = spawn_points[(seed if start_index is None else start_index) % len(spawn_points)]
    waypoint = world.get_map().get_waypoint(start.location)
    points = [_xyz(waypoint.transform.location)]
    length = 0.0
    visited: dict[tuple[int, int], int] = {}
    while length < minimum_length and len(points) < 2400:
        candidates = list(waypoint.next(2.0))
        if not candidates:
            break
        candidates.sort(
            key=lambda item: (
                visited.get((int(item.road_id), int(item.lane_id)), 0),
                int(item.road_id),
                int(item.lane_id),
                float(item.s),
            )
        )
        least = visited.get((int(candidates[0].road_id), int(candidates[0].lane_id)), 0)
        pool = [
            item
            for item in candidates
            if visited.get((int(item.road_id), int(item.lane_id)), 0) == least
        ]
        waypoint = pool[randomizer.randrange(len(pool))]
        key = (int(waypoint.road_id), int(waypoint.lane_id))
        visited[key] = visited.get(key, 0) + 1
        point = _xyz(waypoint.transform.location)
        segment = _distance(points[-1], point)
        if segment < 0.05:
            continue
        points.append(point)
        length += segment
    if length < minimum_length:
        raise RuntimeError(f"unable to build route of {minimum_length:.1f} m; got {length:.1f} m")
    return points


def _roadside_polyline(
    world: Any,
    seed: int,
    minimum_length: float,
    start_index: int | None = None,
) -> list[dict[str, float]]:
    """Create a continuous pedestrian corridor along the edge of a road."""
    centerline = _road_polyline(world, seed, minimum_length, start_index)
    return _offset_roadside(centerline, seed)


def _offset_roadside(
    centerline: list[dict[str, float]], seed: int
) -> list[dict[str, float]]:
    lateral_m = 4.2 + 0.35 * (seed % 3)
    values: list[dict[str, float]] = []
    for index, point in enumerate(centerline):
        previous = centerline[max(0, index - 1)]
        following = centerline[min(len(centerline) - 1, index + 1)]
        dx = float(following["x"]) - float(previous["x"])
        dy = float(following["y"]) - float(previous["y"])
        length = max(math.hypot(dx, dy), 1e-9)
        values.append(
            {
                "x": float(point["x"]) - dy / length * lateral_m,
                "y": float(point["y"]) + dx / length * lateral_m,
                "z": float(point["z"]),
            }
        )
    return values


def _driving_waypoints(world: Any) -> list[Any]:
    map_object = world.get_map()
    cache_key = (id(world), str(map_object.name))
    if cache_key not in _DRIVING_WAYPOINT_CACHE:
        _DRIVING_WAYPOINT_CACHE[cache_key] = list(map_object.generate_waypoints(6.0))
    return _DRIVING_WAYPOINT_CACHE[cache_key]


def _waypoint_leg(
    start: Any, direction: str, minimum_length: float, randomizer: random.Random
) -> list[dict[str, float]]:
    waypoint = start
    points = [_xyz(waypoint.transform.location)]
    length = 0.0
    visited: dict[tuple[int, int], int] = {}
    while length < minimum_length and len(points) < 1600:
        candidates = list(
            waypoint.previous(8.0) if direction == "previous" else waypoint.next(8.0)
        )
        if not candidates:
            break
        candidates.sort(
            key=lambda item: (
                visited.get((int(item.road_id), int(item.lane_id)), 0),
                int(item.road_id),
                int(item.lane_id),
                float(item.s),
            )
        )
        least = visited.get((int(candidates[0].road_id), int(candidates[0].lane_id)), 0)
        pool = [
            item
            for item in candidates
            if visited.get((int(item.road_id), int(item.lane_id)), 0) == least
        ]
        waypoint = pool[randomizer.randrange(len(pool))]
        key = (int(waypoint.road_id), int(waypoint.lane_id))
        visited[key] = visited.get(key, 0) + 1
        point = _xyz(waypoint.transform.location)
        segment = _distance(points[-1], point)
        if segment < 0.05:
            continue
        points.append(point)
        length += segment
    if length < minimum_length * 0.95:
        raise RuntimeError(f"short {direction} waypoint leg: {length:.1f} m")
    return points


def _route_through_waypoint(
    waypoint: Any,
    seed: int,
    before_length: float,
    after_length: float,
    kind: str,
    world: Any | None = None,
) -> list[dict[str, float]]:
    if kind == "human":
        # A lateral road offset is not a pedestrian navigation route and can
        # pass through trees, walls, or buildings. Use the CARLA sidewalk
        # topology for every pedestrian, including distractors.
        if world is None:
            raise ValueError("world is required for a pedestrian route")
        return _sidewalk_polyline(world, seed, before_length + after_length)
    randomizer = random.Random(seed)
    previous = _waypoint_leg(waypoint, "previous", before_length, randomizer)
    following = _waypoint_leg(waypoint, "next", after_length, randomizer)
    centerline = list(reversed(previous)) + following[1:]
    return _offset_roadside(centerline, seed) if kind == "human" else centerline


def _sidewalk_polyline(world: Any, seed: int, minimum_length: float) -> list[dict[str, float]]:
    """Build a frozen route on CARLA's pedestrian navigation mesh."""
    carla = _carla()
    randomizer = random.Random(seed)
    map_object = world.get_map()
    cache_key = (id(world), str(map_object.name))
    candidates = _SIDEWALK_START_CACHE.get(cache_key)
    if candidates is None:
        if hasattr(world, "set_pedestrians_seed"):
            world.set_pedestrians_seed(73013)
        candidates = []
        for _ in range(768):
            location = world.get_random_location_from_navigation()
            if location is None:
                continue
            waypoint = map_object.get_waypoint(
                location, project_to_road=False, lane_type=carla.LaneType.Sidewalk
            )
            if waypoint is not None:
                candidates.append((waypoint, _xyz(location)))
        _SIDEWALK_START_CACHE[cache_key] = candidates
    if not candidates:
        raise RuntimeError("CARLA pedestrian navigation mesh has no sidewalk waypoints")
    waypoint, navigation_location = candidates[seed % len(candidates)]
    def navigation_point(item: Any) -> dict[str, float]:
        # Keep every point on the CARLA sidewalk lane itself. Reusing the
        # random-location offset from the first point can drift through foliage
        # at bends and was the source of the reported tree/building crossings.
        return _xyz(item.transform.location)

    points = [navigation_point(waypoint)]
    length = 0.0
    visited: dict[tuple[int, int], int] = {}
    while length < minimum_length and len(points) < 2400:
        next_points = [
            item
            for item in waypoint.next(2.0)
            if item.lane_type == carla.LaneType.Sidewalk
        ]
        if not next_points:
            break
        next_points.sort(
            key=lambda item: (
                visited.get((int(item.road_id), int(item.lane_id)), 0),
                int(item.road_id),
                int(item.lane_id),
                float(item.s),
            )
        )
        least = visited.get((int(next_points[0].road_id), int(next_points[0].lane_id)), 0)
        pool = [
            item
            for item in next_points
            if visited.get((int(item.road_id), int(item.lane_id)), 0) == least
        ]
        waypoint = pool[randomizer.randrange(len(pool))]
        key = (int(waypoint.road_id), int(waypoint.lane_id))
        visited[key] = visited.get(key, 0) + 1
        point = navigation_point(waypoint)
        segment = _distance(points[-1], point)
        if segment < 0.05:
            continue
        points.append(point)
        length += segment
    if length < minimum_length and len(points) >= 2:
        # Some CARLA sidewalks are finite branches. A pedestrian can naturally
        # turn around at the end, so extend the frozen route by walking the
        # same branch back and forth instead of rejecting the scenario.
        base = list(points)
        reverse = list(reversed(base[:-1]))
        forward = base[1:]
        while length < minimum_length:
            for point in reverse + forward:
                segment = _distance(points[-1], point)
                if segment < 0.05:
                    continue
                points.append(dict(point))
                length += segment
                if length >= minimum_length:
                    break
    if length < minimum_length * 0.8:
        raise RuntimeError(
            f"unable to build sidewalk route of {minimum_length:.1f} m; got {length:.1f} m"
        )
    return points


def _route_samples(
    points: list[dict[str, float]], max_samples: int = 120
) -> list[dict[str, float]]:
    if len(points) <= max_samples:
        return points
    return [
        points[round(index * (len(points) - 1) / (max_samples - 1))]
        for index in range(max_samples)
    ]


def _xy_distance(a: dict[str, float], b: dict[str, float]) -> float:
    return math.hypot(float(a["x"]) - float(b["x"]), float(a["y"]) - float(b["y"]))


def _route_overlap_ratio(
    first: list[dict[str, float]],
    second: list[dict[str, float]],
    threshold_m: float,
) -> float:
    """Measure same-direction reuse; crossings and counterflow are distinct."""
    a = _route_samples(first)
    b = _route_samples(second)

    def headings(values: list[dict[str, float]]) -> list[tuple[float, float]]:
        result = []
        for index in range(len(values)):
            start = values[max(0, index - 1)]
            end = values[min(len(values) - 1, index + 1)]
            dx = float(end["x"]) - float(start["x"])
            dy = float(end["y"]) - float(start["y"])
            length = max(math.hypot(dx, dy), 1e-9)
            result.append((dx / length, dy / length))
        return result

    a_headings = headings(a)
    b_headings = headings(b)

    def directed(
        source: list[dict[str, float]],
        source_headings: list[tuple[float, float]],
        target: list[dict[str, float]],
        target_headings: list[tuple[float, float]],
    ) -> float:
        cell_size = max(threshold_m, 0.01)
        grid: dict[tuple[int, int], list[int]] = {}
        for index, point in enumerate(target):
            cell = (
                math.floor(float(point["x"]) / cell_size),
                math.floor(float(point["y"]) / cell_size),
            )
            grid.setdefault(cell, []).append(index)
        direction_limit = math.cos(math.radians(45.0))
        close = 0
        for index, point in enumerate(source):
            cell_x = math.floor(float(point["x"]) / cell_size)
            cell_y = math.floor(float(point["y"]) / cell_size)
            matched = False
            for delta_x in (-1, 0, 1):
                for delta_y in (-1, 0, 1):
                    for other_index in grid.get((cell_x + delta_x, cell_y + delta_y), ()):
                        other = target[other_index]
                        if (
                            _xy_distance(point, other) <= threshold_m
                            and source_headings[index][0] * target_headings[other_index][0]
                            + source_headings[index][1] * target_headings[other_index][1]
                            >= direction_limit
                        ):
                            matched = True
                            break
                    if matched:
                        break
                if matched:
                    break
            close += matched
        return close / max(1, len(source))

    return max(
        directed(a, a_headings, b, b_headings),
        directed(b, b_headings, a, a_headings),
    )


def _route_minimum_distance(
    first: list[dict[str, float]], second: list[dict[str, float]]
) -> float:
    a = _route_samples(first, 80)
    b = _route_samples(second, 80)
    return min(_xy_distance(point, other) for point in a for other in b)


def _trajectory_timed_minimum_distance(
    first: list[dict[str, Any]], second: list[dict[str, Any]]
) -> float:
    count = min(len(first), len(second))
    stride = max(1, count // 160)
    return min(
        _xy_distance(first[index]["position"], second[index]["position"])
        for index in range(0, count, stride)
    )


def _polyline_length(points: list[dict[str, float]]) -> float:
    return sum(_distance(a, b) for a, b in zip(points, points[1:]))


def _aligned_route_start_distance(
    route: list[dict[str, float]],
    interaction_position: dict[str, float],
    interaction_distance_m: float,
    horizon_distance_m: float,
) -> tuple[float, float] | None:
    """Find a contiguous route window that reaches an interaction point on time."""
    total_length = _polyline_length(route)
    latest_start = total_length - horizon_distance_m
    if latest_start < 0.0:
        return None
    travelled = 0.0
    best: tuple[float, float] | None = None
    for index, point in enumerate(route):
        if index:
            travelled += _distance(route[index - 1], point)
        start_distance = travelled - interaction_distance_m
        if start_distance < 0.0 or start_distance > latest_start:
            continue
        separation = _xy_distance(point, interaction_position)
        if best is None or separation < best[1]:
            best = (start_distance, separation)
    return best


def _build_route(
    world: Any,
    kind: str,
    seed: int,
    minimum_length: float,
    start_index: int | None = None,
) -> list[dict[str, float]]:
    if kind == "human":
        return _sidewalk_polyline(world, seed, minimum_length)
    if kind == "vehicle":
        return _road_polyline(world, seed, minimum_length, start_index)
    raise ValueError(f"unsupported ground target kind: {kind}")


def _select_target_route(
    world: Any,
    row: dict[str, Any],
    accepted: list[list[dict[str, float]]],
) -> tuple[list[dict[str, float]], int, dict[str, float]]:
    """Choose a map-valid route while avoiding duplicates selected earlier."""
    kind = row["target_kind"]
    frame_count = int(row["max_observation_frames"])
    minimum_length = frame_count * SPEEDS[kind] / float(row["observation_hz"]) + 80.0
    start_separation = 7.0 if kind == "human" else 14.0
    overlap_threshold = 2.5 if kind == "human" else 5.0
    best: tuple[float, list[dict[str, float]], int, dict[str, float]] | None = None
    spawn_count = len(world.get_map().get_spawn_points())
    attempts = 128 if kind == "human" else 64
    route_slot = int(row.get("route_slot", row["replicate"]))
    for attempt in range(attempts):
        seed = stable_seed(row["route_seed"], "ground-target-route", attempt)
        start_index = None
        if spawn_count:
            start_index = (route_slot + 37 * attempt) % spawn_count
        try:
            candidate = _build_route(world, kind, seed, minimum_length, start_index)
        except RuntimeError:
            continue
        trajectory = _target_reference(
            candidate,
            kind,
            frame_count,
            float(row["observation_hz"]),
        )
        if kind == "human":
            # Pedestrians need an explicit body sweep because older roadside
            # offsets could cut through vegetation. Vehicles already lie on
            # CARLA's Driving topology; its broad overhead traffic-light boxes
            # are not valid ground-vehicle collision volumes.
            safety = WorldSafetyModel.from_world(world)
            unsafe = False
            for index in range(len(trajectory)):
                position = trajectory[index]["position"]
                if not safety.point_is_clear(
                    position,
                    horizontal_radius=0.42,
                    vertical_radius=0.85,
                ):
                    unsafe = True
                    break
                if index and not safety.segment_is_clear(
                    trajectory[index - 1]["position"],
                    position,
                    horizontal_radius=0.42,
                    vertical_radius=0.85,
                    sample_step_m=0.30,
                ):
                    unsafe = True
                    break
            if unsafe:
                continue
        tracker_probe_scenario = {
            **row,
            "reference_target_trajectory": trajectory,
            "desired_distance_m": DISTANCES[kind],
        }
        try:
            _, tracker_probe = plan_tracker_route(world, tracker_probe_scenario)
        except RuntimeError:
            continue
        if (
            float(tracker_probe["max_lift_m"]) > 5.0
            or int(tracker_probe["lift_frame_count"]) > max(80, frame_count // 5)
            or int(tracker_probe["lift_event_count"]) > 3
        ):
            continue
        overlaps = [
            _route_overlap_ratio(candidate, previous, overlap_threshold)
            for previous in accepted
        ]
        starts = [
            _xy_distance(candidate[0], previous[0]) for previous in accepted
        ]
        maximum_overlap = max(overlaps, default=0.0)
        nearest_start = min(starts, default=9999.0)
        score = maximum_overlap + max(0.0, start_separation - nearest_start) / start_separation
        metrics = {
            "maximum_prior_route_overlap": round(maximum_overlap, 6),
            "nearest_prior_start_m": round(nearest_start, 3),
            "candidate_attempt": float(attempt),
        }
        if best is None or score < best[0]:
            best = (score, candidate, seed, metrics)
        if maximum_overlap <= 0.45 and nearest_start >= start_separation:
            break
    if best is None:
        raise RuntimeError(f"unable to plan target route for {row['scenario_id']}")
    _, route, seed, metrics = best
    return route, seed, metrics


def _select_distractor_routes(
    world: Any,
    row: dict[str, Any],
    target_route: list[dict[str, float]],
    target: list[dict[str, Any]],
    tracker: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if row["task_id"] in DISTRACTOR_TASKS:
        specifications = [
            (row["target_kind"], "independent_crossing_identity_distractor"),
            (row["target_kind"], "independent_diverging_identity_distractor"),
        ]
    elif row["task_id"] == "B4":
        specifications = [("vehicle", "independent_continuous_occluder")]
    else:
        return []

    planned: list[dict[str, Any]] = []
    for index, (kind, purpose) in enumerate(specifications):
        frame_count = len(target)
        horizon_distance = frame_count * SPEEDS[kind] / float(row["observation_hz"])
        threshold = 2.5 if kind == "human" else 5.0
        if row["task_id"] in DISTRACTOR_TASKS and index == 1:
            trajectory = _reverse_counterflow_trajectory(
                target, 2.0 if kind == "human" else 3.5
            )
            route = [dict(item["position"]) for item in trajectory]
            timed_distance = _trajectory_timed_minimum_distance(target, trajectory)
            target_overlap = _route_overlap_ratio(target_route, route, threshold)
            prior_overlap = max(
                (
                    _route_overlap_ratio(item["route"], route, threshold)
                    for item in planned
                ),
                default=0.0,
            )
            planned.append(
                {
                    "kind": kind,
                    "purpose": "counterflow_identity_distractor",
                    "route": route,
                    "trajectory": trajectory,
                    "route_seed": stable_seed(
                        row["route_seed"], "counterflow-distractor", index
                    ),
                    "metrics": {
                        "target_route_overlap": round(target_overlap, 6),
                        "prior_distractor_overlap": round(prior_overlap, 6),
                        "minimum_geometry_distance_m": round(timed_distance, 3),
                        "minimum_timed_distance_m": round(timed_distance, 3),
                        "planned_interaction_frame": frame_count // 2,
                        "route_start_distance_m": 0.0,
                        "interaction_direction_delta_deg": 180.0,
                        "candidate_attempt": 0,
                    },
                }
            )
            continue
        best: tuple[float, dict[str, Any]] | None = None
        interaction_fraction = (
            0.50 if row["task_id"] == "B4" else (0.30 if index == 0 else 0.65)
        )
        interaction_frame = min(
            frame_count - 1, max(0, round((frame_count - 1) * interaction_fraction))
        )
        if row["task_id"] == "B4":
            interaction_position = {
                axis: (
                    float(target[interaction_frame]["position"][axis])
                    + float(tracker[interaction_frame]["position"][axis])
                )
                / 2.0
                for axis in "xyz"
            }
            desired_interaction = 6.0
        else:
            interaction_position = target[interaction_frame]["position"]
            desired_interaction = 20.0 if kind == "vehicle" else 15.0
        interaction_distance = interaction_frame * SPEEDS[kind] / float(row["observation_hz"])
        waypoints = sorted(
            _driving_waypoints(world),
            key=lambda waypoint: _xy_distance(
                _xyz(waypoint.transform.location), interaction_position
            ),
        )
        candidate_limit = min(len(waypoints), 128 if kind == "vehicle" else 64)
        candidate_offset = stable_seed(row["route_seed"], index, "nearby-waypoint") % max(
            1, min(candidate_limit, 7)
        )
        for attempt in range(candidate_limit):
            seed = stable_seed(row["route_seed"], "independent-distractor", index, attempt)
            waypoint = waypoints[(attempt + candidate_offset) % candidate_limit]
            try:
                route = _route_through_waypoint(
                    waypoint,
                    seed,
                    before_length=interaction_distance + 24.0,
                    after_length=horizon_distance - interaction_distance + 24.0,
                    kind=kind,
                    world=world,
                )
            except RuntimeError:
                continue
            alignment = _aligned_route_start_distance(
                route,
                interaction_position,
                interaction_distance,
                horizon_distance,
            )
            if alignment is None:
                continue
            start_distance, geometry_distance = alignment
            trajectory = _target_reference(
                route,
                kind,
                frame_count,
                float(row["observation_hz"]),
                start_distance_m=start_distance,
            )
            target_overlap = _route_overlap_ratio(target_route, route, threshold)
            prior_overlap = max(
                (
                    _route_overlap_ratio(item["route"], route, threshold)
                    for item in planned
                ),
                default=0.0,
            )
            if row["task_id"] == "B4":
                interaction_reference = [
                    {
                        "position": {
                            axis: (
                                float(target[frame]["position"][axis])
                                + float(tracker[frame]["position"][axis])
                            )
                            / 2.0
                            for axis in "xyz"
                        }
                    }
                    for frame in range(frame_count)
                ]
                timed_distance = _trajectory_timed_minimum_distance(
                    interaction_reference, trajectory
                )
            else:
                timed_distance = _trajectory_timed_minimum_distance(target, trajectory)
            direction_delta = abs(
                (
                    float(trajectory[interaction_frame]["yaw_deg"])
                    - float(target[interaction_frame]["yaw_deg"])
                    + 180.0
                )
                % 360.0
                - 180.0
            )
            if row["task_id"] in DISTRACTOR_TASKS:
                desired_direction_delta = 90.0 if index == 0 else 180.0
                minimum_direction_delta = 0.0 if index == 0 else 120.0
                direction_penalty = abs(
                    direction_delta - desired_direction_delta
                ) * 0.25
            else:
                desired_direction_delta = 0.0
                minimum_direction_delta = 0.0
                direction_penalty = 0.0
            overlap_penalty = max(0.0, target_overlap - 0.35) * 120.0
            prior_penalty = max(0.0, prior_overlap - 0.30) * 120.0
            interaction_penalty = timed_distance * 0.20
            far_penalty = max(0.0, geometry_distance - desired_interaction) * 2.0
            score = (
                overlap_penalty
                + prior_penalty
                + interaction_penalty
                + far_penalty
                + direction_penalty
            )
            plan = {
                "kind": kind,
                "purpose": purpose,
                "route": route,
                "trajectory": trajectory,
                "route_seed": seed,
                "metrics": {
                    "target_route_overlap": round(target_overlap, 6),
                    "prior_distractor_overlap": round(prior_overlap, 6),
                    "minimum_geometry_distance_m": round(geometry_distance, 3),
                    "minimum_timed_distance_m": round(timed_distance, 3),
                    "planned_interaction_frame": interaction_frame,
                    "route_start_distance_m": round(start_distance, 3),
                    "interaction_direction_delta_deg": round(direction_delta, 3),
                    "candidate_attempt": attempt,
                },
            }
            if best is None or score < best[0]:
                best = (score, plan)
            if (
                target_overlap <= 0.35
                and prior_overlap <= 0.45
                and geometry_distance <= desired_interaction
                and timed_distance <= desired_interaction
                and direction_delta >= minimum_direction_delta
            ):
                break
        if best is None:
            raise RuntimeError(f"unable to plan distractor {index} for {row['scenario_id']}")
        planned.append(best[1])
    return planned


def _sample_polyline(
    points: list[dict[str, float]], distance_m: float
) -> tuple[dict[str, float], dict[str, float]]:
    remaining = max(0.0, distance_m)
    for start, end in zip(points, points[1:]):
        length = _distance(start, end)
        if remaining <= length:
            ratio = remaining / max(length, 1e-9)
            position = {
                key: start[key] + ratio * (end[key] - start[key]) for key in "xyz"
            }
            tangent = {key: (end[key] - start[key]) / max(length, 1e-9) for key in "xyz"}
            return position, tangent
        remaining -= length
    end, start = points[-1], points[-2]
    length = max(_distance(start, end), 1e-9)
    tangent = {key: (end[key] - start[key]) / length for key in "xyz"}
    return dict(end), tangent


def _extend_walking_route(
    points: list[dict[str, float]], minimum_length: float
) -> list[dict[str, float]]:
    """Extend an audited sidewalk route by natural endpoint turnarounds."""
    if len(points) < 2:
        raise ValueError("walking route requires at least two points")
    extended = [dict(point) for point in points]
    length = sum(_distance(a, b) for a, b in zip(extended, extended[1:]))
    reverse = [dict(point) for point in reversed(points[:-1])]
    forward = [dict(point) for point in points[1:]]
    while length < minimum_length:
        for point in reverse + forward:
            segment = _distance(extended[-1], point)
            if segment < 0.05:
                continue
            extended.append(dict(point))
            length += segment
            if length >= minimum_length:
                break
    return extended


def _target_reference(
    points: list[dict[str, float]],
    kind: str,
    frames: int,
    hz: float,
    start_distance_m: float = 0.0,
) -> list[dict[str, Any]]:
    speed = SPEEDS[kind]
    z_offset = HEIGHTS[kind]
    values = []
    for frame in range(frames):
        position, tangent = _sample_polyline(
            points, start_distance_m + frame * speed / hz
        )
        position["z"] += z_offset
        velocity = {key: tangent[key] * speed for key in "xyz"}
        yaw = math.degrees(math.atan2(tangent["y"], tangent["x"]))
        values.append(
            {
                "frame": frame,
                "time_s": (frame + 1) / hz,
                "position": position,
                "velocity": velocity,
                "yaw_deg": yaw,
            }
        )
    return values


def _bearing_for(row: dict[str, Any]) -> float:
    if "initial_target_bearing_deg" in row:
        return float(row["initial_target_bearing_deg"])
    task = row["task_id"]
    if task in {"B1", "B2", "B3", "B4"}:
        sectors = (-150.0, -90.0, 90.0, 150.0)
        return sectors[int(row["replicate"]) % len(sectors)]
    return 0.0


def _tracker_reference(
    target: list[dict[str, Any]], row: dict[str, Any]
) -> list[dict[str, Any]]:
    kind = row["target_kind"]
    return generate_tracker_reference(
        target,
        kind=kind,
        task_id=row["task_id"],
        observation_hz=float(row["observation_hz"]),
        desired_distance_m=DISTANCES[kind],
        bearing_deg=_bearing_for(row),
        height_offset_m=2.0 if kind != "uav" else 1.5,
    )


def _offset_trajectory(
    reference: list[dict[str, Any]], lateral_m: float, phase: float
) -> list[dict[str, Any]]:
    values = []
    for row in reference:
        yaw = math.radians(float(row["yaw_deg"]))
        crossing = lateral_m * math.cos(row["frame"] / 45.0 + phase)
        copied = json.loads(json.dumps(row))
        copied["position"]["x"] += -math.sin(yaw) * crossing
        copied["position"]["y"] += math.cos(yaw) * crossing
        values.append(copied)
    return values


def _discriminative_trajectory(
    target: list[dict[str, Any]],
    mode: str,
    lateral_m: float,
    phase_fraction: float = 0.20,
) -> list[dict[str, Any]]:
    """Build an identity distractor that does not simply shadow the target.

    ``counterflow`` starts a short distance ahead and travels toward the target.
    ``same_then_counterflow`` shares the initial direction briefly and then
    performs a U-turn. Both remain on a parallel copy of the audited route, so
    cars stay on the road and pedestrians stay on the sidewalk while their
    temporal motion can no longer be substituted by the tracker GT.
    """
    if len(target) < 3:
        return _offset_trajectory(target, lateral_m, 0.0)
    count = len(target)
    split = max(12, min(count - 2, round(count * phase_fraction)))
    # Counterflow starts about 30% along the route, giving a sustained
    # opposite-direction segment instead of a barely visible one-frame flip.
    lead = max(12, min(count - 2, round(count * 0.30)))

    def shifted(point: dict[str, Any], reference: dict[str, Any], offset: float) -> dict[str, float]:
        yaw = math.radians(float(reference.get("yaw_deg", 0.0)))
        return {
            "x": float(point["position"]["x"]) - math.sin(yaw) * offset,
            "y": float(point["position"]["y"]) + math.cos(yaw) * offset,
            "z": float(point["position"]["z"]),
        }

    values: list[dict[str, Any]] = []
    for frame, current in enumerate(target):
        if mode == "counterflow":
            # Move backward to the route origin, then make one natural U-turn
            # and continue forward on the same road.
            source_index = abs(lead - frame) if frame <= 2 * lead else frame - lead
        elif frame < split:
            source_index = frame
        else:
            # Follow first, reverse to the origin, then continue forward again.
            source_index = abs(split - (frame - split))
        source_index = min(count - 1, source_index)
        source = target[source_index]
        position = shifted(source, source, lateral_m)
        previous = values[-1]["position"] if values else position
        dx = position["x"] - previous["x"]
        dy = position["y"] - previous["y"]
        yaw = math.degrees(math.atan2(dy, dx)) if math.hypot(dx, dy) > 1e-6 else float(current.get("yaw_deg", 0.0))
        values.append(
            {
                "frame": frame,
                "time_s": float(current.get("time_s", frame / 10.0)),
                "position": position,
                "velocity": {"x": dx * 10.0, "y": dy * 10.0, "z": 0.0},
                "yaw_deg": yaw,
            }
        )
    if len(values) > 1:
        first_dx = values[1]["position"]["x"] - values[0]["position"]["x"]
        first_dy = values[1]["position"]["y"] - values[0]["position"]["y"]
        first_dt = max(
            1e-6, float(values[1]["time_s"]) - float(values[0]["time_s"])
        )
        values[0]["velocity"] = {
            "x": first_dx / first_dt,
            "y": first_dy / first_dt,
            "z": 0.0,
        }
        if math.hypot(first_dx, first_dy) > 1e-6:
            values[0]["yaw_deg"] = math.degrees(math.atan2(first_dy, first_dx))
    return values


def _reverse_counterflow_trajectory(
    target: list[dict[str, Any]], lateral_m: float
) -> list[dict[str, Any]]:
    """Traverse the target corridor in reverse on a laterally separated path."""
    values: list[dict[str, Any]] = []
    for frame, source in enumerate(reversed(target)):
        yaw = math.radians(float(source["yaw_deg"]))
        position = {
            "x": float(source["position"]["x"]) - math.sin(yaw) * lateral_m,
            "y": float(source["position"]["y"]) + math.cos(yaw) * lateral_m,
            "z": float(source["position"]["z"]),
        }
        previous = values[-1]["position"] if values else position
        dt = 0.1 if not values else max(
            1e-6, float(target[frame]["time_s"]) - float(target[frame - 1]["time_s"])
        )
        dx = position["x"] - previous["x"]
        dy = position["y"] - previous["y"]
        values.append(
            {
                "frame": frame,
                "time_s": float(target[frame]["time_s"]),
                "position": position,
                "velocity": {"x": dx / dt, "y": dy / dt, "z": 0.0},
                "yaw_deg": (
                    math.degrees(math.atan2(dy, dx))
                    if math.hypot(dx, dy) > 1e-6
                    else (float(source["yaw_deg"]) + 180.0) % 360.0
                ),
            }
        )
    if len(values) > 1:
        values[0]["velocity"] = dict(values[1]["velocity"])
        values[0]["yaw_deg"] = float(values[1]["yaw_deg"])
    return values


def _occluder_trajectory(
    target: list[dict[str, Any]], tracker: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Place a large opaque actor on the expert line of sight for 8 seconds."""
    values = []
    for frame, (target_row, tracker_row) in enumerate(zip(target, tracker)):
        if 200 <= frame < 280:
            position = {
                key: (
                    float(target_row["position"][key])
                    + float(tracker_row["position"][key])
                )
                / 2.0
                for key in "xyz"
            }
            position["z"] -= 1.25
        else:
            position = {
                "x": float(target_row["position"]["x"]) + 500.0,
                "y": float(target_row["position"]["y"]) + 500.0,
                "z": float(target_row["position"]["z"]) + 50.0,
            }
        values.append(
            {
                "frame": frame,
                "time_s": target_row["time_s"],
                "position": position,
                "velocity": {"x": 0.0, "y": 0.0, "z": 0.0},
                "yaw_deg": float(target_row["yaw_deg"]) + 90.0,
            }
        )
    return values


def _build_distractor_replays(
    row: dict[str, Any], plans: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    return [
        {
            "purpose": plan["purpose"],
            "route_mode": (
                "counterflow_offset_corridor"
                if plan["purpose"] == "counterflow_identity_distractor"
                else "independent_map_route_time_aligned"
            ),
            "target_kind": plan["kind"],
            "route_seed": plan["route_seed"],
            "route_metrics": plan["metrics"],
            "route": plan["route"],
            "blueprint": (
                "vehicle.firetruck.actors"
                if row["task_id"] == "B4"
                else appearance_blueprint(
                    plan["kind"], int(row["appearance_seed"]), index + 1
                )
            ),
            "spawn": {
                **plan["trajectory"][0]["position"],
                "z": plan["trajectory"][0]["position"]["z"]
                - (HEIGHTS["human"] - WALKER_SPAWN_LIFT)
                if plan["kind"] == "human"
                else plan["trajectory"][0]["position"]["z"],
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": plan["trajectory"][0]["yaw_deg"],
            },
            "trajectory": plan["trajectory"],
        }
        for index, plan in enumerate(plans)
    ]


def materialize_row(
    world: Any,
    row: dict[str, Any],
    frames: int | None = None,
    route_override: list[dict[str, float]] | None = None,
    effective_route_seed: int | None = None,
    route_selection_metrics: dict[str, float] | None = None,
) -> dict[str, Any]:
    scenario = dict(row)
    frame_count = int(frames or row["max_observation_frames"])
    hz = float(row["observation_hz"])
    speed = SPEEDS[row["target_kind"]]
    minimum_length = frame_count * speed / hz + 80.0
    if route_override is not None:
        route = (
            _extend_walking_route(route_override, minimum_length)
            if row["target_kind"] == "human"
            else list(route_override)
        )
        if _polyline_length(route) + 1e-3 < minimum_length:
            raise RuntimeError(
                f"short target route for {row['scenario_id']}: "
                f"{_polyline_length(route):.1f} < {minimum_length:.1f} m"
            )
    else:
        route = (
            _sidewalk_polyline(world, int(row["route_seed"]), minimum_length)
            if row["target_kind"] == "human"
            else _road_polyline(world, int(row["route_seed"]), minimum_length)
        )
    target = _target_reference(route, row["target_kind"], frame_count, hz)
    tracker_seed_scenario = {
        **row,
        "reference_target_trajectory": target,
        "desired_distance_m": DISTANCES[row["target_kind"]],
    }
    tracker, tracker_safety = plan_tracker_route(world, tracker_seed_scenario)
    distractor_plans = _select_distractor_routes(
        world, row, route, target, tracker
    )
    first_target = target[0]
    first_tracker = tracker[0]
    target_spawn_position = dict(first_target["position"])
    if row["target_kind"] == "human":
        target_spawn_position["z"] -= HEIGHTS["human"] - WALKER_SPAWN_LIFT
    scenario.update(
        {
            "materialized": True,
            "materializer": "carla_topology_static_collision_v5",
            "route_seed_requested": int(row["route_seed"]),
            "route_seed": int(effective_route_seed or row["route_seed"]),
            "route_selection_metrics": route_selection_metrics or {},
            "max_observation_frames": frame_count,
            "target_blueprint": appearance_blueprint(
                row["target_kind"], int(row["appearance_seed"])
            ),
            "target_speed_mps": speed,
            "target_spawn": {
                **target_spawn_position,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": first_target["yaw_deg"],
            },
            "tracker_spawn": {
                **first_tracker["position"],
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": first_tracker["yaw_deg"],
            },
            "target_route": [
                {
                    **point,
                    "z": point["z"]
                    + (0.0 if row["target_kind"] == "human" else HEIGHTS[row["target_kind"]]),
                }
                for point in route
            ],
            "reference_target_trajectory": target,
            "reference_tracker_trajectory": tracker,
            "tracker_route_safety": tracker_safety,
            "desired_distance_m": DISTANCES[row["target_kind"]],
            "valid_distance_m": {
                "min": max(1.0, DISTANCES[row["target_kind"]] * 0.35),
                "max": DISTANCES[row["target_kind"]] * 2.5,
            },
        }
    )
    if distractor_plans:
        scenario["distractor_replays"] = _build_distractor_replays(
            row, distractor_plans
        )
    return scenario


def materialize_manifest(
    manifest: Path,
    output: Path,
    host: str = "127.0.0.1",
    port: int = 2000,
    frames: int | None = None,
    limit: int | None = None,
    route_source: Path | None = None,
    replan_distractors: bool = False,
    scenario_id: str | None = None,
) -> dict[str, Any]:
    carla = _carla()
    client = carla.Client(host, port)
    client.set_timeout(120.0)
    rows = load_manifest(manifest)
    if scenario_id is not None:
        rows = [row for row in rows if row["scenario_id"] == scenario_id]
        if not rows:
            raise ValueError(f"scenario id is not present in manifest: {scenario_id}")
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        rows = rows[:limit]
    output.mkdir(parents=True, exist_ok=True)
    by_map: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_map.setdefault(row["map_asset"], []).append(row)
    generated = []
    for map_asset, map_rows in by_map.items():
        world = client.load_world(map_asset)
        accepted_routes: dict[str, list[list[dict[str, float]]]] = {
            "human": [],
            "vehicle": [],
        }
        for row in map_rows:
            path = output / f"{row['scenario_id']}.json"
            if path.exists():
                existing = load_json(path)
                if existing.get("scenario_id") != row["scenario_id"]:
                    raise ValueError(f"scenario id mismatch in {path}")
                accepted_routes[row["target_kind"]].append(existing["target_route"])
                if replan_distractors and (
                    row["task_id"] in DISTRACTOR_TASKS or row["task_id"] == "B4"
                ):
                    plans = _select_distractor_routes(
                        world,
                        existing,
                        existing["target_route"],
                        existing["reference_target_trajectory"],
                        existing["reference_tracker_trajectory"],
                    )
                    existing["distractor_replays"] = _build_distractor_replays(
                        existing, plans
                    )
                    existing["distractor_materializer"] = (
                        "independent_map_route_time_aligned_v2"
                    )
                    path.write_text(
                        json.dumps(existing, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8",
                    )
                generated.append(row["scenario_id"])
                continue
            route_override = None
            effective_route_seed = int(row["route_seed"])
            route_metrics: dict[str, float] = {}
            if route_source is not None and row["target_kind"] == "human":
                source_path = route_source / f"{row['scenario_id']}.json"
                if not source_path.is_file():
                    raise FileNotFoundError(f"missing audited route source: {source_path}")
                route_override = load_json(source_path)["target_route"]
            else:
                route_override, effective_route_seed, route_metrics = _select_target_route(
                    world,
                    row,
                    accepted_routes[row["target_kind"]],
                )
            accepted_routes[row["target_kind"]].append(route_override)
            scenario = materialize_row(
                world,
                row,
                frames,
                route_override,
                effective_route_seed,
                route_metrics,
            )
            path.write_text(
                json.dumps(scenario, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            generated.append(row["scenario_id"])
    summary = {
        "manifest": str(manifest.resolve()),
        "output": str(output.resolve()),
        "generated": len(generated),
        "frames_per_scenario": frames,
        "scenario_ids": generated,
    }
    (output / "materialization_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--route-source", type=Path)
    parser.add_argument("--replan-distractors", action="store_true")
    parser.add_argument("--scenario-id")
    args = parser.parse_args()
    print(
        json.dumps(
            materialize_manifest(
                args.manifest,
                args.output,
                args.host,
                args.port,
                args.frames,
                args.limit,
                args.route_source,
                args.replan_distractors,
                args.scenario_id,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
