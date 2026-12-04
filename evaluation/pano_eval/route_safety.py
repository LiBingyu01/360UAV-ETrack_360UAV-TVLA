from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable


HAZARD_LABELS = (
    "Buildings",
    "Vegetation",
    "Poles",
    "TrafficLight",
    "TrafficSigns",
    "Static",
    "Walls",
    "Fences",
    "GuardRail",
    "Rock",
    "Bridge",
)

_WORLD_SAFETY_CACHE: dict[tuple[int, str], "WorldSafetyModel"] = {}


@dataclass(frozen=True)
class ObstacleBox:
    label: str
    x: float
    y: float
    z: float
    extent_x: float
    extent_y: float
    extent_z: float
    yaw_deg: float

    @property
    def top(self) -> float:
        return self.z + self.extent_z


class WorldSafetyModel:
    """A deterministic, query-efficient view of CARLA static collision space."""

    def __init__(self, boxes: Iterable[ObstacleBox], cell_size: float = 12.0):
        self.boxes = list(boxes)
        self.cell_size = float(cell_size)
        self.grid: dict[tuple[int, int], list[int]] = {}
        for index, box in enumerate(self.boxes):
            radius = math.hypot(box.extent_x, box.extent_y) + 2.5
            min_x = math.floor((box.x - radius) / self.cell_size)
            max_x = math.floor((box.x + radius) / self.cell_size)
            min_y = math.floor((box.y - radius) / self.cell_size)
            max_y = math.floor((box.y + radius) / self.cell_size)
            for cell_x in range(min_x, max_x + 1):
                for cell_y in range(min_y, max_y + 1):
                    self.grid.setdefault((cell_x, cell_y), []).append(index)

    @classmethod
    def from_world(cls, world: Any) -> "WorldSafetyModel":
        import carla

        map_name = str(world.get_map().name)
        cache_key = (id(world), map_name)
        cached = _WORLD_SAFETY_CACHE.get(cache_key)
        if cached is not None:
            return cached

        boxes: list[ObstacleBox] = []
        for label_name in HAZARD_LABELS:
            label = getattr(carla.CityObjectLabel, label_name)
            for value in world.get_level_bbs(label):
                extent_x = float(value.extent.x)
                extent_y = float(value.extent.y)
                extent_z = float(value.extent.z)
                # UE occasionally exports malformed vegetation proxy bounds.
                if min(extent_x, extent_y, extent_z) <= 0.0:
                    continue
                maximum_extent = 35.0 if label_name == "Vegetation" else 250.0
                if max(extent_x, extent_y) > maximum_extent or extent_z > 180.0:
                    continue
                if float(value.location.z) + extent_z < -2.0:
                    continue
                boxes.append(
                    ObstacleBox(
                        label=label_name,
                        x=float(value.location.x),
                        y=float(value.location.y),
                        z=float(value.location.z),
                        extent_x=extent_x,
                        extent_y=extent_y,
                        extent_z=extent_z,
                        yaw_deg=float(value.rotation.yaw),
                    )
                )
        model = cls(boxes)
        _WORLD_SAFETY_CACHE[cache_key] = model
        return model

    def nearby(self, point: dict[str, float], radius: float = 3.0) -> list[ObstacleBox]:
        cell_radius = max(1, math.ceil(radius / self.cell_size))
        cell_x = math.floor(float(point["x"]) / self.cell_size)
        cell_y = math.floor(float(point["y"]) / self.cell_size)
        indices: set[int] = set()
        for dx in range(-cell_radius, cell_radius + 1):
            for dy in range(-cell_radius, cell_radius + 1):
                indices.update(self.grid.get((cell_x + dx, cell_y + dy), ()))
        return [self.boxes[index] for index in indices]

    @staticmethod
    def _intersects_box(
        point: dict[str, float],
        box: ObstacleBox,
        horizontal_radius: float,
        vertical_radius: float,
    ) -> bool:
        yaw = math.radians(-box.yaw_deg)
        dx = float(point["x"]) - box.x
        dy = float(point["y"]) - box.y
        local_x = math.cos(yaw) * dx - math.sin(yaw) * dy
        local_y = math.sin(yaw) * dx + math.cos(yaw) * dy
        if abs(local_x) > box.extent_x + horizontal_radius:
            return False
        if abs(local_y) > box.extent_y + horizontal_radius:
            return False
        return abs(float(point["z"]) - box.z) <= box.extent_z + vertical_radius

    def collisions(
        self,
        point: dict[str, float],
        *,
        horizontal_radius: float,
        vertical_radius: float,
    ) -> list[ObstacleBox]:
        return [
            box
            for box in self.nearby(point, horizontal_radius + 2.0)
            if self._intersects_box(point, box, horizontal_radius, vertical_radius)
        ]

    def point_is_clear(
        self,
        point: dict[str, float],
        *,
        horizontal_radius: float,
        vertical_radius: float,
    ) -> bool:
        return not self.collisions(
            point,
            horizontal_radius=horizontal_radius,
            vertical_radius=vertical_radius,
        )

    def segment_is_clear(
        self,
        start: dict[str, float],
        end: dict[str, float],
        *,
        horizontal_radius: float,
        vertical_radius: float,
        sample_step_m: float = 0.35,
    ) -> bool:
        length = math.sqrt(sum((float(end[k]) - float(start[k])) ** 2 for k in "xyz"))
        samples = max(1, math.ceil(length / sample_step_m))
        for index in range(samples + 1):
            alpha = index / samples
            point = {
                key: float(start[key]) + alpha * (float(end[key]) - float(start[key]))
                for key in "xyz"
            }
            if not self.point_is_clear(
                point,
                horizontal_radius=horizontal_radius,
                vertical_radius=vertical_radius,
            ):
                return False
        return True

    def segment_collisions(
        self,
        start: dict[str, float],
        end: dict[str, float],
        *,
        horizontal_radius: float,
        vertical_radius: float,
        sample_step_m: float = 0.35,
    ) -> list[ObstacleBox]:
        length = math.sqrt(sum((float(end[k]) - float(start[k])) ** 2 for k in "xyz"))
        samples = max(1, math.ceil(length / sample_step_m))
        found: dict[tuple[str, float, float, float], ObstacleBox] = {}
        for index in range(samples + 1):
            alpha = index / samples
            point = {
                key: float(start[key]) + alpha * (float(end[key]) - float(start[key]))
                for key in "xyz"
            }
            for box in self.collisions(
                point,
                horizontal_radius=horizontal_radius,
                vertical_radius=vertical_radius,
            ):
                found[(box.label, box.x, box.y, box.z)] = box
        return list(found.values())


def _smooth(values: list[float], radius: int) -> list[float]:
    if radius <= 0 or len(values) < 3:
        return list(values)
    prefix = [0.0]
    for value in values:
        prefix.append(prefix[-1] + float(value))
    result = []
    for index in range(len(values)):
        start = max(0, index - radius)
        end = min(len(values), index + radius + 1)
        result.append((prefix[end] - prefix[start]) / (end - start))
    return result


def _rate_limited_envelope(
    required: list[float],
    baseline: list[float],
    *,
    hz: float,
    climb_rate_mps: float,
    descent_rate_mps: float,
) -> list[float]:
    values = [max(float(a), float(b)) for a, b in zip(required, baseline)]
    climb_step = climb_rate_mps / hz
    descent_step = descent_rate_mps / hz
    for index in range(len(values) - 2, -1, -1):
        values[index] = max(values[index], values[index + 1] - climb_step)
    for index in range(1, len(values)):
        values[index] = max(values[index], values[index - 1] - descent_step)
    # Never retain tiny numerical lifts. This is important for a stable visual height.
    return [base if value - base < 0.08 else value for value, base in zip(values, baseline)]


def _contiguous_lift_intervals(
    altitude: list[float], baseline: list[float], threshold: float = 0.10
) -> list[dict[str, float | int]]:
    intervals: list[dict[str, float | int]] = []
    start: int | None = None
    maximum = 0.0
    for index, (value, base) in enumerate(zip(altitude, baseline)):
        lift = float(value) - float(base)
        if lift > threshold:
            if start is None:
                start = index
                maximum = lift
            else:
                maximum = max(maximum, lift)
        elif start is not None:
            intervals.append(
                {"start_frame": start, "end_frame": index - 1, "max_lift_m": round(maximum, 3)}
            )
            start = None
            maximum = 0.0
    if start is not None:
        intervals.append(
            {"start_frame": start, "end_frame": len(altitude) - 1, "max_lift_m": round(maximum, 3)}
        )
    return intervals


def plan_tracker_route(world: Any, scenario: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Project a causal pursuit path into a collision-free road corridor.

    XY avoidance is preferred. Z changes are event-based and are only introduced
    when no same-height lane candidate clears the static collision volumes.
    """
    from .tracker_reference import generate_tracker_reference

    target = scenario["reference_target_trajectory"]
    hz = float(scenario["observation_hz"])
    raw = generate_tracker_reference(
        target,
        kind=str(scenario["target_kind"]),
        task_id=str(scenario["task_id"]),
        observation_hz=hz,
        desired_distance_m=float(scenario["desired_distance_m"]),
        bearing_deg=float(scenario.get("initial_target_bearing_deg", 0.0)),
        height_offset_m=2.0,
    )
    safety = WorldSafetyModel.from_world(world)
    horizontal_radius = 0.85
    vertical_radius = 0.55
    nominal_agl = 3.05 if scenario["target_kind"] == "human" else 3.45
    side_sign = -1.0 if int(scenario.get("replicate", 0)) % 2 else 1.0

    candidate_frames: list[list[dict[str, Any]]] = []
    baseline_z: list[float] = []

    for frame, (raw_row, target_row) in enumerate(zip(raw, target)):
        raw_position = raw_row["position"]
        target_position = target_row["position"]
        velocity = target_row.get("velocity", {})
        vx = float(velocity.get("x", 0.0))
        vy = float(velocity.get("y", 0.0))
        yaw = (
            math.atan2(vy, vx)
            if math.hypot(vx, vy) > 0.05
            else math.radians(float(target_row.get("yaw_deg", 0.0)))
        )
        normal = {"x": -math.sin(yaw), "y": math.cos(yaw)}
        # The causal pursuit reference is continuous. Explore a narrow lateral
        # corridor around it instead of projecting every frame to the nearest
        # map lane (which can switch roads instantaneously at intersections).
        offsets = [side_sign * 0.75 * index for index in range(0, 7)] + [
            -side_sign * 0.75 * index for index in range(1, 7)
        ]
        target_center_height = 1.05 if scenario["target_kind"] == "human" else 0.55
        ground_z = float(target_position["z"]) - target_center_height
        nominal_z = ground_z + nominal_agl
        candidates: list[dict[str, Any]] = []
        for lateral in offsets:
            candidate = {
                "x": float(raw_position["x"]) + normal["x"] * lateral,
                "y": float(raw_position["y"]) + normal["y"] * lateral,
                "z": nominal_z,
            }
            collisions = safety.collisions(
                candidate,
                horizontal_radius=horizontal_radius,
                vertical_radius=vertical_radius,
            )
            raw_cost = math.hypot(
                candidate["x"] - float(raw_position["x"]),
                candidate["y"] - float(raw_position["y"]),
            )
            candidates.append(
                {
                    "position": candidate,
                    "lateral": float(lateral),
                    "point_collisions": collisions,
                    "raw_cost": raw_cost,
                }
            )
        candidate_frames.append(candidates)
        baseline_z.append(nominal_z)

    overfly_labels = {"Poles", "TrafficLight", "TrafficSigns", "Static"}

    def collision_cost(boxes: list[ObstacleBox], base_z: float) -> float:
        if not boxes:
            return 0.0
        required_lift = max(box.top + vertical_radius + 0.75 - base_z for box in boxes)
        if any(box.label not in overfly_labels for box in boxes) or required_lift > 5.0:
            return math.inf
        return 120.0 + max(0.0, required_lift) * 25.0

    # Global dynamic programming avoids the greedy lane-switching failure mode:
    # the route starts a lateral detour before a tree/sign and rejoins smoothly
    # after it, instead of discovering the obstacle one 10 Hz frame too late.
    costs: list[list[float]] = []
    parents: list[list[int]] = []
    first_costs = [
        candidate["raw_cost"]
        + collision_cost(candidate["point_collisions"], baseline_z[0])
        for candidate in candidate_frames[0]
    ]
    costs.append(first_costs)
    parents.append([-1] * len(first_costs))
    for frame in range(1, len(candidate_frames)):
        frame_costs = [math.inf] * len(candidate_frames[frame])
        frame_parents = [-1] * len(candidate_frames[frame])
        for current_index, current in enumerate(candidate_frames[frame]):
            point_penalty = collision_cost(
                current["point_collisions"], baseline_z[frame]
            )
            if not math.isfinite(point_penalty):
                continue
            for previous_index, previous in enumerate(candidate_frames[frame - 1]):
                previous_cost = costs[frame - 1][previous_index]
                if not math.isfinite(previous_cost):
                    continue
                transition_distance = math.hypot(
                    current["position"]["x"] - previous["position"]["x"],
                    current["position"]["y"] - previous["position"]["y"],
                )
                # At 10 Hz a 5.5 m/s platform can move at most about 0.55 m
                # per observation. Allow a small margin for turns, but never
                # accept a lane-projection jump that would look like a teleport.
                if transition_distance > 1.05:
                    continue
                transition_boxes = safety.segment_collisions(
                    previous["position"],
                    current["position"],
                    horizontal_radius=horizontal_radius,
                    vertical_radius=vertical_radius,
                )
                transition_penalty = collision_cost(
                    transition_boxes, min(baseline_z[frame - 1], baseline_z[frame])
                )
                if not math.isfinite(transition_penalty):
                    continue
                lateral_change = abs(current["lateral"] - previous["lateral"])
                value = (
                    previous_cost
                    + current["raw_cost"] * 0.04
                    + lateral_change * 3.0
                    + point_penalty
                    + transition_penalty
                )
                if value < frame_costs[current_index]:
                    frame_costs[current_index] = value
                    frame_parents[current_index] = previous_index
        if not any(math.isfinite(value) for value in frame_costs):
            raise RuntimeError(
                f"no collision-free tracker corridor for {scenario['scenario_id']} frame {frame}"
            )
        costs.append(frame_costs)
        parents.append(frame_parents)

    selected_indices = [0] * len(candidate_frames)
    selected_indices[-1] = min(
        range(len(costs[-1])), key=lambda index: costs[-1][index]
    )
    for frame in range(len(candidate_frames) - 1, 0, -1):
        selected_indices[frame - 1] = parents[frame][selected_indices[frame]]
    lane_values = [
        candidate_frames[frame][index]["position"]
        for frame, index in enumerate(selected_indices)
    ]
    selected_labels = [
        {box.label for box in candidate_frames[frame][index]["point_collisions"]}
        for frame, index in enumerate(selected_indices)
    ]
    required_z = []
    for frame, index in enumerate(selected_indices):
        boxes = candidate_frames[frame][index]["point_collisions"]
        required_z.append(
            max(
                [baseline_z[frame]]
                + [box.top + vertical_radius + 0.75 for box in boxes]
            )
        )

    # Road elevation is smoothed only to suppress map-mesh centimetre noise;
    # it is not an arbitrary altitude controller.
    smoothed_baseline = _smooth(baseline_z, max(1, round(hz * 0.4)))
    required_above_ground = [
        smoothed_baseline[index] + max(0.0, required_z[index] - baseline_z[index])
        for index in range(len(required_z))
    ]
    safe_z = _rate_limited_envelope(
        required_above_ground,
        smoothed_baseline,
        hz=hz,
        climb_rate_mps=1.0,
        descent_rate_mps=0.8,
    )

    # Sweep each transition at the nominal altitude. Only compact street
    # furniture may trigger a bounded overflight. Trees/buildings/walls must be
    # avoided in XY; treating their top as an altitude request creates the
    # unrealistic 20--30 m excursions seen in the previous GT.
    swept_required = list(required_above_ground)
    forbidden: list[tuple[int, str]] = []
    for index, lane in enumerate(lane_values):
        nominal_point = {**lane, "z": smoothed_baseline[index]}
        collisions = safety.collisions(
            nominal_point,
            horizontal_radius=horizontal_radius,
            vertical_radius=vertical_radius,
        )
        if index:
            previous_nominal = {
                **lane_values[index - 1],
                "z": smoothed_baseline[index - 1],
            }
            collisions.extend(
                safety.segment_collisions(
                    previous_nominal,
                    nominal_point,
                    horizontal_radius=horizontal_radius,
                    vertical_radius=vertical_radius,
                )
            )
        for box in collisions:
            lift = box.top + vertical_radius + 0.75 - smoothed_baseline[index]
            if box.label not in overfly_labels or lift > 5.0:
                forbidden.append((index, box.label))
            else:
                swept_required[index] = max(
                    swept_required[index], box.top + vertical_radius + 0.75
                )
    if forbidden:
        raise RuntimeError(
            f"forbidden static corridor for {scenario['scenario_id']}: "
            f"{forbidden[:8]}"
        )
    safe_z = _rate_limited_envelope(
        swept_required,
        smoothed_baseline,
        hz=hz,
        climb_rate_mps=1.0,
        descent_rate_mps=0.8,
    )

    values: list[dict[str, Any]] = []
    fixed_yaw = float(raw[0]["yaw_deg"])
    for frame, (lane, altitude) in enumerate(zip(lane_values, safe_z)):
        position = {"x": lane["x"], "y": lane["y"], "z": altitude}
        previous_position = values[-1]["position"] if values else position
        velocity = {
            key: (float(position[key]) - float(previous_position[key])) * hz for key in "xyz"
        }
        values.append(
            {
                "frame": frame,
                "time_s": (frame + 1) / hz,
                "position": position,
                "velocity": velocity,
                "yaw_deg": fixed_yaw,
            }
        )

    collision_frames: list[int] = []
    for index, position in enumerate(row["position"] for row in values):
        if not safety.point_is_clear(
            position,
            horizontal_radius=horizontal_radius,
            vertical_radius=vertical_radius,
        ):
            collision_frames.append(index)
    largest_step = max(
        (
            math.hypot(
                values[index]["position"]["x"]
                - values[index - 1]["position"]["x"],
                values[index]["position"]["y"]
                - values[index - 1]["position"]["y"],
            )
            for index in range(1, len(values))
        ),
        default=0.0,
    )
    if largest_step > 1.05:
        raise RuntimeError(
            f"tracker route discontinuity for {scenario['scenario_id']}: {largest_step:.2f} m"
        )
        if index and not safety.segment_is_clear(
            values[index - 1]["position"],
            position,
            horizontal_radius=horizontal_radius,
            vertical_radius=vertical_radius,
        ):
            collision_frames.append(index)
    intervals = _contiguous_lift_intervals(safe_z, smoothed_baseline)
    audit = {
        "version": "road_corridor_static_obb_v2",
        "nominal_agl_m": nominal_agl,
        "altitude_policy": "constant_agl; xy_avoidance_first; event_lift_only",
        "lift_event_count": len(intervals),
        "lift_intervals": intervals,
        "lift_frame_count": sum(
            1 for value, base in zip(safe_z, smoothed_baseline) if value - base > 0.10
        ),
        "max_lift_m": round(max(value - base for value, base in zip(safe_z, smoothed_baseline)), 3),
        "maximum_xy_step_m": round(largest_step, 4),
        "static_collision_frame_count": len(set(collision_frames)),
        "static_collision_frames": sorted(set(collision_frames))[:50],
        "hazard_labels_triggered": sorted(set().union(*selected_labels)),
        "yaw_unchanged": True,
    }
    if collision_frames:
        raise RuntimeError(
            f"unsafe tracker path for {scenario['scenario_id']}: {len(set(collision_frames))} frames"
        )
    return values, audit

