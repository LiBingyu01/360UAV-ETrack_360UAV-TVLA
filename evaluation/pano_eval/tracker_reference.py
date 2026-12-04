from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TrackerDynamics:
    delay_s: float
    direction_time_s: float
    position_gain: float
    velocity_gain: float
    max_speed_mps: float
    max_acceleration_mps2: float


DYNAMICS = {
    "human": TrackerDynamics(0.45, 3.2, 0.55, 1.10, 3.0, 1.8),
    "vehicle": TrackerDynamics(0.55, 2.8, 0.62, 1.05, 6.0, 3.0),
    "uav": TrackerDynamics(0.50, 3.0, 0.60, 1.05, 5.5, 2.6),
}


class OnlineTrackerController:
    """Causal visualization controller driven only by current/past target state."""

    def __init__(
        self,
        *,
        kind: str,
        task_id: str,
        observation_hz: float,
        desired_distance_m: float,
        tracker_position: dict[str, float],
        target_position: dict[str, float],
        target_velocity: dict[str, float],
        safe_altitude_profile: list[float] | None = None,
    ) -> None:
        self.dynamics = DYNAMICS[kind]
        self.task_id = task_id
        self.hz = float(observation_hz)
        self.dt = 1.0 / self.hz
        self.desired_distance_m = float(desired_distance_m)
        self.delay_frames = max(1, round(self.dynamics.delay_s * self.hz))
        self.height_offset_m = float(tracker_position["z"]) - float(target_position["z"])
        self.offset_direction = _unit_xy(
            {
                "x": float(tracker_position["x"]) - float(target_position["x"]),
                "y": float(tracker_position["y"]) - float(target_position["y"]),
            },
            {"x": -1.0, "y": 0.0},
        )
        self.filtered_target_velocity = {
            key: float(target_velocity[key]) for key in "xyz"
        }
        self.command_velocity = {"x": 0.0, "y": 0.0, "z": 0.0}
        self.history: list[tuple[dict[str, float], dict[str, float]]] = [
            (dict(target_position), dict(target_velocity))
        ]
        self.safe_altitude_profile = list(safe_altitude_profile or [])

    def step(
        self,
        frame: int,
        tracker_position: dict[str, float],
        target_position: dict[str, float],
        target_velocity: dict[str, float],
        obstacles: list[tuple[str, dict[str, float], dict[str, float]]] | None = None,
    ) -> dict[str, float]:
        self.history.append((dict(target_position), dict(target_velocity)))
        observed_position, observed_velocity = self.history[
            max(0, len(self.history) - 1 - self.delay_frames)
        ]
        velocity_alpha = 1.0 - math.exp(-self.dt / 0.45)
        for key in "xyz":
            self.filtered_target_velocity[key] += velocity_alpha * (
                observed_velocity[key] - self.filtered_target_velocity[key]
            )
        trailing = _unit_xy(
            {
                "x": -self.filtered_target_velocity["x"],
                "y": -self.filtered_target_velocity["y"],
            },
            self.offset_direction,
        )
        direction_alpha = 1.0 - math.exp(-self.dt / self.dynamics.direction_time_s)
        self.offset_direction = _unit_xy(
            {
                "x": (1.0 - direction_alpha) * self.offset_direction["x"]
                + direction_alpha * trailing["x"],
                "y": (1.0 - direction_alpha) * self.offset_direction["y"]
                + direction_alpha * trailing["y"],
            },
            self.offset_direction,
        )
        desired_distance = self.desired_distance_m
        if self.task_id == "A4":
            desired_distance = max(
                self.desired_distance_m,
                self.desired_distance_m * 2.0 - frame * self.dt * 0.8,
            )
        desired_position = {
            "x": observed_position["x"] + desired_distance * self.offset_direction["x"],
            "y": observed_position["y"] + desired_distance * self.offset_direction["y"],
            "z": observed_position["z"] + self.height_offset_m,
        }
        if self.safe_altitude_profile:
            safe_index = min(max(int(frame), 0), len(self.safe_altitude_profile) - 1)
            desired_position["z"] = max(
                desired_position["z"], self.safe_altitude_profile[safe_index]
            )
        # Natural actor motion can diverge slightly from its planned replay.
        # Use live distractor states to start a smooth climb before their
        # collision volumes intersect the camera carrier.
        for obstacle_kind, obstacle_position, obstacle_velocity in obstacles or []:
            relative_x = float(obstacle_position["x"]) - float(tracker_position["x"])
            relative_y = float(obstacle_position["y"]) - float(tracker_position["y"])
            horizontal_distance = math.hypot(relative_x, relative_y)
            warning_radius = 24.0 if obstacle_kind == "vehicle" else 14.0
            if horizontal_distance >= warning_radius:
                continue
            relative_vx = float(obstacle_velocity["x"]) - self.command_velocity["x"]
            relative_vy = float(obstacle_velocity["y"]) - self.command_velocity["y"]
            closing_speed = -(
                relative_x * relative_vx + relative_y * relative_vy
            ) / max(horizontal_distance, 1e-6)
            if closing_speed < -0.5 and horizontal_distance > warning_radius * 0.45:
                continue
            influence = max(
                0.0,
                min(1.0, (warning_radius - horizontal_distance) / (warning_radius * 0.65)),
            )
            desired_position["z"] = max(
                desired_position["z"],
                float(obstacle_position["z"]) + 2.0 + 5.0 * influence,
            )
        distance = math.sqrt(
            sum(
                (float(tracker_position[key]) - float(target_position[key])) ** 2
                for key in "xyz"
            )
        )
        correction_scale = (
            0.45
            if desired_distance * 0.82 <= distance <= desired_distance * 1.28
            else 1.0
        )
        acceleration = {
            key: self.dynamics.position_gain
            * correction_scale
            * (desired_position[key] - float(tracker_position[key]))
            + self.dynamics.velocity_gain
            * (self.filtered_target_velocity[key] - self.command_velocity[key])
            for key in "xyz"
        }
        acceleration = _clamp_vector(
            acceleration, self.dynamics.max_acceleration_mps2
        )
        self.command_velocity = {
            key: self.command_velocity[key] + acceleration[key] * self.dt
            for key in "xyz"
        }
        self.command_velocity = _clamp_vector(
            self.command_velocity, self.dynamics.max_speed_mps
        )
        return dict(self.command_velocity)


def _length(value: dict[str, float], axes: str = "xyz") -> float:
    return math.sqrt(sum(float(value[key]) ** 2 for key in axes))


def _unit_xy(value: dict[str, float], fallback: dict[str, float]) -> dict[str, float]:
    length = math.hypot(float(value["x"]), float(value["y"]))
    if length < 1e-6:
        return dict(fallback)
    return {"x": float(value["x"]) / length, "y": float(value["y"]) / length}


def _clamp_vector(value: dict[str, float], limit: float) -> dict[str, float]:
    length = _length(value)
    if length <= limit or length < 1e-9:
        return value
    scale = limit / length
    return {key: float(value[key]) * scale for key in "xyz"}


def initial_tracker_position(
    target: list[dict[str, Any]],
    *,
    desired_distance_m: float,
    bearing_deg: float,
    height_offset_m: float,
    task_id: str,
) -> dict[str, float]:
    initial_distance = desired_distance_m * (2.0 if task_id == "A4" else 1.0)
    target_row = target[0]
    angle = math.radians(float(target_row["yaw_deg"]) + 180.0 + bearing_deg)
    return {
        "x": float(target_row["position"]["x"]) + initial_distance * math.cos(angle),
        "y": float(target_row["position"]["y"]) + initial_distance * math.sin(angle),
        "z": float(target_row["position"]["z"]) + height_offset_m,
    }


def generate_tracker_reference(
    target: list[dict[str, Any]],
    *,
    kind: str,
    task_id: str,
    observation_hz: float,
    desired_distance_m: float,
    bearing_deg: float,
    height_offset_m: float,
) -> list[dict[str, Any]]:
    """Generate a causal fixed-yaw pursuit trajectory for the camera platform.

    The camera starts at the protocol-defined viewpoint, then follows delayed
    target motion through an acceleration-limited controller. Its preferred
    viewpoint rotates gradually toward a trailing view, so a target turn causes
    a smooth cut/lag instead of a rigid copy of the target path.
    """
    if not target:
        return []
    if kind not in DYNAMICS:
        raise ValueError(f"unsupported target kind: {kind}")
    hz = float(observation_hz)
    if hz <= 0.0:
        raise ValueError("observation_hz must be positive")

    dynamics = DYNAMICS[kind]
    dt = 1.0 / hz
    delay_frames = max(1, round(dynamics.delay_s * hz))
    position = initial_tracker_position(
        target,
        desired_distance_m=desired_distance_m,
        bearing_deg=bearing_deg,
        height_offset_m=height_offset_m,
        task_id=task_id,
    )
    velocity = {"x": 0.0, "y": 0.0, "z": 0.0}
    target_start = target[0]["position"]
    offset_direction = _unit_xy(
        {
            "x": position["x"] - float(target_start["x"]),
            "y": position["y"] - float(target_start["y"]),
        },
        {"x": -1.0, "y": 0.0},
    )
    filtered_target_velocity = {
        key: float(target[0].get("velocity", {}).get(key, 0.0)) for key in "xyz"
    }
    fixed_yaw = float(target[0]["yaw_deg"])
    values: list[dict[str, Any]] = []

    for frame in range(len(target)):
        if frame > 0:
            observed = target[max(0, frame - delay_frames)]
            observed_position = {
                key: float(observed["position"][key]) for key in "xyz"
            }
            observed_velocity = {
                key: float(observed.get("velocity", {}).get(key, 0.0)) for key in "xyz"
            }
            velocity_alpha = 1.0 - math.exp(-dt / 0.45)
            for key in "xyz":
                filtered_target_velocity[key] += velocity_alpha * (
                    observed_velocity[key] - filtered_target_velocity[key]
                )

            trailing = _unit_xy(
                {
                    "x": -filtered_target_velocity["x"],
                    "y": -filtered_target_velocity["y"],
                },
                offset_direction,
            )
            direction_alpha = 1.0 - math.exp(-dt / dynamics.direction_time_s)
            offset_direction = _unit_xy(
                {
                    "x": (1.0 - direction_alpha) * offset_direction["x"]
                    + direction_alpha * trailing["x"],
                    "y": (1.0 - direction_alpha) * offset_direction["y"]
                    + direction_alpha * trailing["y"],
                },
                offset_direction,
            )

            desired_distance = desired_distance_m
            if task_id == "A4":
                desired_distance = max(
                    desired_distance_m,
                    desired_distance_m * 2.0 - frame * dt * 0.8,
                )
            desired_position = {
                "x": observed_position["x"] + desired_distance * offset_direction["x"],
                "y": observed_position["y"] + desired_distance * offset_direction["y"],
                "z": observed_position["z"] + height_offset_m,
            }
            error = {key: desired_position[key] - position[key] for key in "xyz"}

            current_target = target[frame]["position"]
            current_distance = math.sqrt(
                sum(
                    (position[key] - float(current_target[key])) ** 2
                    for key in "xyz"
                )
            )
            # Inside the acceptable distance band, soften position correction.
            # This lets a human operator keep momentum instead of continuously
            # forcing the exact same relative pose.
            correction_scale = (
                0.45
                if desired_distance * 0.82 <= current_distance <= desired_distance * 1.28
                else 1.0
            )
            acceleration = {
                key: dynamics.position_gain * correction_scale * error[key]
                + dynamics.velocity_gain * (filtered_target_velocity[key] - velocity[key])
                for key in "xyz"
            }
            acceleration = _clamp_vector(acceleration, dynamics.max_acceleration_mps2)
            velocity = {
                key: velocity[key] + acceleration[key] * dt for key in "xyz"
            }
            velocity = _clamp_vector(velocity, dynamics.max_speed_mps)
            position = {key: position[key] + velocity[key] * dt for key in "xyz"}

        values.append(
            {
                "frame": frame,
                "time_s": (frame + 1) / hz,
                "position": dict(position),
                "velocity": dict(velocity),
                "yaw_deg": fixed_yaw,
            }
        )
    return values
