from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import queue
import random
import shutil
import time
from pathlib import Path
from typing import Any

from .media import EpisodeMediaWriter
from .metrics import evaluate_episode
from .policy import load_policy, normalize_action
from .tracker_reference import OnlineTrackerController
from .continuous_vehicle import ContinuousVehicle
from .initial_velocity import requested_initial_velocity, verify_first_observation


_LINEAR_TO_SRGB_LUT = bytes(
    round(255.0 * ((value / 255.0) ** (1.0 / 2.2))) for value in range(256)
)

# CARLA 0.10 / UE5.5's walker bridge expects roughly 20 command units for
# every metric m/s. The actor transform still follows the audited GT exactly;
# this multiplier only keeps the skeletal walk cycle from looking like sliding.
_WALKER_ANIMATION_SPEED_SCALE = 20.0


def _carla() -> Any:
    try:
        import carla
    except ImportError as error:
        raise RuntimeError(
            "CARLA PythonAPI is unavailable. Install the client matching CARLA 0.10.0."
        ) from error
    return carla


def load_scenario(path: Path) -> dict[str, Any]:
    scenario = json.loads(path.read_text(encoding="utf-8"))
    if any(os.environ.get(k) for k in ('PANO_VISUALIZATION_MODE','PANO_EXPERT_SCENARIO','PANO_DIAGNOSTIC_WARMUP')):
        raise ValueError('Expert/visualization overrides are forbidden in generic_tracking final1')

    if not scenario.get("materialized"):
        raise ValueError("online runner requires a materialized GT scenario")
    required = (
        "scenario_id",
        "map_asset",
        "instruction",
        "tracker_spawn",
        "target_spawn",
        "target_blueprint",
        "target_route",
    )
    missing = [key for key in required if not scenario.get(key)]
    if missing:
        raise ValueError(f"materialized scenario is missing: {missing}")
    if float(scenario.get("yaw_rate_deg_s", 0.0)) != 0.0:
        raise ValueError("Pano-3T evaluation requires yaw_rate_deg_s=0")
    requested_initial_velocity(scenario)
    return scenario


def make_transform(carla: Any, value: dict[str, float]) -> Any:
    return carla.Transform(
        carla.Location(x=value["x"], y=value["y"], z=value["z"]),
        carla.Rotation(
            roll=value.get("roll", 0.0),
            pitch=value.get("pitch", 0.0),
            yaw=value.get("yaw", 0.0),
        ),
    )


def spawn_actor_with_vertical_retry(world: Any, blueprint: Any, transform: Any) -> Any:
    carla = _carla()
    for z_lift in (0.0, 0.25, 0.5, 1.0, 1.5):
        candidate = carla.Transform(
            carla.Location(
                x=float(transform.location.x),
                y=float(transform.location.y),
                z=float(transform.location.z) + z_lift,
            ),
            transform.rotation,
        )
        actor = world.try_spawn_actor(blueprint, candidate)
        if actor is not None:
            return actor
    raise RuntimeError("actor spawn failed after vertical collision retries")


def vector(value: Any) -> dict[str, float]:
    return {"x": float(value.x), "y": float(value.y), "z": float(value.z)}


def actor_position(actor: Any) -> dict[str, float]:
    """Return a metric point at the actor center, including walker bbox offset."""
    location = actor.get_location()
    if str(getattr(actor, "type_id", "")).startswith("walker."):
        try:
            location = actor.get_transform().transform(actor.bounding_box.location)
        except (AttributeError, RuntimeError):
            pass
    return vector(location)


def body_to_world(action: tuple[float, float, float], yaw_deg: float) -> tuple[float, float, float]:
    yaw = math.radians(yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    return (
        c * action[0] - s * action[1],
        s * action[0] + c * action[1],
        action[2],
    )


def world_to_body(action: dict[str, float], yaw_deg: float) -> tuple[float, float, float]:
    yaw = math.radians(yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    return (
        c * action["x"] + s * action["y"],
        -s * action["x"] + c * action["y"],
        action["z"],
    )


def planned_tracker_command(
    reference: list[dict[str, Any]],
    frame: int,
    tracker_position: dict[str, float],
    hz: float,
    max_speed_mps: float,
) -> dict[str, float]:
    """Track the audited GT path with feed-forward plus position feedback."""
    current_index = min(max(int(frame), 0), len(reference) - 1)
    lookahead_index = min(current_index + max(2, round(hz * 0.3)), len(reference) - 1)
    current = reference[current_index]
    lookahead = reference[lookahead_index]
    horizon_s = max(1.0 / hz, (lookahead_index - current_index) / hz)
    command = {
        key: (
            (float(lookahead["position"][key]) - float(current["position"][key]))
            / horizon_s
            + 1.25
            * (float(current["position"][key]) - float(tracker_position[key]))
        )
        for key in "xyz"
    }
    length = math.sqrt(sum(value * value for value in command.values()))
    if length > max_speed_mps:
        scale = max_speed_mps / length
        command = {key: value * scale for key, value in command.items()}
    return command


def apply_tracker_command(client: Any, carla: Any, actor: Any, action: tuple[float, float, float], yaw_deg: float) -> None:
    world_action = body_to_world(action, yaw_deg)
    responses = client.apply_batch_sync(
        [
            carla.command.ApplyTargetVelocity(
                actor.id, carla.Vector3D(*world_action)
            ),
            carla.command.ApplyTargetAngularVelocity(
                actor.id, carla.Vector3D(0.0, 0.0, 0.0)
            ),
        ],
        False,
    )
    errors = [response.error for response in responses if response.error]
    if errors:
        raise RuntimeError(f"tracker command failed: {errors}")


class TargetDriver:
    def __init__(self, client: Any, world: Any, actor: Any, scenario: dict[str, Any]):
        self.client = client
        self.world = world
        self.actor = actor
        self.scenario = scenario
        self.owned: list[Any] = []

    def update(self, frame: int, substep: int, ticks_per_observation: int) -> None:
        return None

    def begin_episode(self) -> None:
        return None

    def close(self) -> None:
        for actor in reversed(self.owned):
            try:
                actor.stop()
            except (AttributeError, RuntimeError):
                pass
            try:
                actor.destroy()
            except RuntimeError:
                pass


class VehicleDriver(TargetDriver):
    def __init__(self, client: Any, world: Any, actor: Any, scenario: dict[str, Any]):
        super().__init__(client, world, actor, scenario)
        carla = _carla()
        self.carla = carla
        self.path = [carla.Location(**point) for point in scenario["target_route"]]
        self.index = 1 if len(self.path) > 1 else 0
        self.desired_speed = max(1.0, float(scenario.get("target_speed_mps", 3.0)))

    def begin_episode(self) -> None:
        return

    def update(self, frame: int, substep: int, ticks_per_observation: int) -> None:
        self.index = apply_vehicle_route_control(
            self.actor, self.path, self.index, self.desired_speed, self.carla
        )


def apply_vehicle_route_control(
    actor: Any,
    path: list[Any],
    index: int,
    desired_speed: float,
    carla: Any,
) -> int:
    """Drive a wheeled actor along a route without CARLA Traffic Manager."""
    if not path:
        actor.apply_control(carla.VehicleControl(brake=1.0))
        return 0
    location = actor.get_location()
    while index < len(path) - 1 and location.distance(path[index]) < 2.5:
        index += 1
    target = path[index]
    dx = float(target.x) - float(location.x)
    dy = float(target.y) - float(location.y)
    desired_yaw = math.degrees(math.atan2(dy, dx))
    current_yaw = float(actor.get_transform().rotation.yaw)
    yaw_error = (desired_yaw - current_yaw + 180.0) % 360.0 - 180.0
    velocity = actor.get_velocity()
    speed = math.hypot(float(velocity.x), float(velocity.y))
    at_end = index >= len(path) - 1 and math.hypot(dx, dy) < 1.5
    brake = 1.0 if at_end else max(0.0, min(0.6, (speed - desired_speed) * 0.35))
    throttle = 0.0 if brake > 0.05 else max(
        0.18, min(0.75, 0.30 + (desired_speed - speed) * 0.18)
    )
    actor.apply_control(
        carla.VehicleControl(
            throttle=throttle,
            steer=max(-1.0, min(1.0, yaw_error / 35.0)),
            brake=brake,
            hand_brake=False,
        )
    )
    return index


class WalkerDriver(TargetDriver):
    def __init__(self, client: Any, world: Any, actor: Any, scenario: dict[str, Any]):
        super().__init__(client, world, actor, scenario)
        carla = _carla()
        self.carla = carla
        self.route = [carla.Location(**point) for point in scenario["target_route"]]
        self.index = 1 if len(self.route) > 1 else 0
        self.max_speed = max(0.5, float(scenario.get("target_speed_mps", 1.5)))
        self.speed_command_scale = _WALKER_ANIMATION_SPEED_SCALE
        self.started = False

    def begin_episode(self) -> None:
        self.started = True

    def update(self, frame: int, substep: int, ticks_per_observation: int) -> None:
        if not self.started:
            return
        location = self.actor.get_location()
        target = self.route[self.index]
        error_x = float(target.x) - float(location.x)
        error_y = float(target.y) - float(location.y)
        if math.hypot(error_x, error_y) < 1.0 and self.index < len(self.route) - 1:
            self.index += 1
            target = self.route[self.index]
            error_x = float(target.x) - float(location.x)
            error_y = float(target.y) - float(location.y)
        norm = max(math.hypot(error_x, error_y), 1e-9)
        velocity_x = self.max_speed * error_x / norm
        velocity_y = self.max_speed * error_y / norm
        speed = math.hypot(velocity_x, velocity_y)
        speed_limit = max(1.0, self.max_speed * 1.5)
        if speed > speed_limit:
            velocity_x *= speed_limit / speed
            velocity_y *= speed_limit / speed
            speed = speed_limit
        direction_norm = max(speed, 1e-9)
        self.actor.apply_control(
            self.carla.WalkerControl(
                direction=self.carla.Vector3D(
                    x=velocity_x / direction_norm,
                    y=velocity_y / direction_norm,
                    z=0.0,
                ),
                # UE5.5's walker bridge consumes centimeters per simulation
                # step here; the measured conversion is about 20 command
                # units per m/s. Scaling keeps motion and gait continuous.
                speed=speed * self.speed_command_scale,
                jump=False,
            )
        )


class AerialDriver(TargetDriver):
    def __init__(self, client: Any, world: Any, actor: Any, scenario: dict[str, Any]):
        super().__init__(client, world, actor, scenario)
        carla = _carla()
        self.carla = carla
        self.route = [carla.Location(**point) for point in scenario["target_route"]]
        self.index = 1 if len(self.route) > 1 else 0
        self.speed = max(0.5, float(scenario.get("target_speed_mps", 3.0)))

    def update(self, frame: int, substep: int, ticks_per_observation: int) -> None:
        location = self.actor.get_location()
        if self.index < len(self.route) - 1 and location.distance(self.route[self.index]) < 1.5:
            self.index += 1
        target = self.route[self.index]
        delta = (target.x - location.x, target.y - location.y, target.z - location.z)
        norm = max(math.sqrt(sum(value * value for value in delta)), 1e-9)
        velocity = self.carla.Vector3D(*(self.speed * value / norm for value in delta))
        responses = self.client.apply_batch_sync(
            [
                self.carla.command.ApplyTargetVelocity(self.actor.id, velocity),
                self.carla.command.ApplyTargetAngularVelocity(
                    self.actor.id, self.carla.Vector3D(0.0, 0.0, 0.0)
                ),
            ],
            False,
        )
        if any(response.error for response in responses):
            raise RuntimeError("aerial target command failed")


def interpolated_reference(
    values: list[dict[str, Any]],
    frame: int,
    substep: int,
    ticks_per_observation: int,
) -> dict[str, float]:
    """Interpolate hidden 10 Hz GT onto the simulation tick timeline."""
    alpha = 0.0 if frame <= 0 else (substep + 1) / ticks_per_observation
    return interpolated_reference_phase(values, frame, alpha)


def interpolated_reference_phase(
    values: list[dict[str, Any]], frame: int, alpha: float
) -> dict[str, float]:
    """Interpolate one observation interval at an explicit phase in [0, 1]."""
    current_index = min(max(frame, 0), len(values) - 1)
    previous_index = max(0, current_index - 1)
    alpha = 0.0 if current_index == 0 else min(max(float(alpha), 0.0), 1.0)
    previous = values[previous_index]
    current = values[current_index]
    result = {
        key: float(previous["position"][key])
        + alpha * (float(current["position"][key]) - float(previous["position"][key]))
        for key in "xyz"
    }
    previous_yaw = reference_yaw(previous)
    current_yaw = reference_yaw(current, previous_yaw)
    yaw_delta = (current_yaw - previous_yaw + 180.0) % 360.0 - 180.0
    result["yaw"] = previous_yaw + alpha * yaw_delta
    return result


def reference_yaw(value: dict[str, Any], fallback: float = 0.0) -> float:
    """Use measured motion to recover target heading from legacy GT exports."""
    velocity = value.get("velocity") or {}
    vx = float(velocity.get("x", 0.0))
    vy = float(velocity.get("y", 0.0))
    if math.hypot(vx, vy) >= 0.1:
        return math.degrees(math.atan2(vy, vx))
    return float(value.get("yaw_deg", fallback))


class ReplayTargetDriver(TargetDriver):
    """Replay private target GT so every submitted model sees the same motion."""

    def __init__(self, client: Any, world: Any, actor: Any, scenario: dict[str, Any]):
        super().__init__(client, world, actor, scenario)
        self.carla = _carla()
        self.reference = scenario.get("walker_control_reference", scenario["reference_target_trajectory"])
        self.is_walker = str(actor.type_id).startswith("walker.")
        self.is_vehicle = str(actor.type_id).startswith("vehicle.") and str(
            actor.type_id
        ) != "vehicle.pano_uav"
        self.walker_spawn_z_offset = (
            float(scenario["target_spawn"]["z"])
            - float(self.reference[0]["position"]["z"])
            if self.is_walker
            else 0.0
        )
        self.walker_started = False
        self.walker_route = [
            self.carla.Location(**point) for point in scenario.get("target_route", [])
        ]
        self.walker_route_index = 1 if len(self.walker_route) > 1 else 0
        self.continuous_vehicle = (
            ContinuousVehicle(actor, scenario.get('vehicle_control_reference', self.reference), scenario['simulation_hz'], self.carla, scenario.get('vehicle_control_config'))
            if self.is_vehicle and scenario.get('vehicle_motion_mode') == 'continuous_physics_v1' else None
        )
        if not self.is_walker and not self.is_vehicle:
            actor.set_simulate_physics(False)

    def begin_episode(self) -> None:
        return

    def _update_walker_destination(self) -> None:
        if self.walker_route:
            self.walker_controller.go_to_location(
                self.walker_route[self.walker_route_index]
            )

    def update(self, frame: int, substep: int, ticks_per_observation: int) -> None:
        value = interpolated_reference(
            self.reference, frame, substep, ticks_per_observation
        )
        if self.is_walker:
            start_alpha = 0.0 if frame <= 0 else substep / ticks_per_observation
            start = interpolated_reference_phase(self.reference, frame, start_alpha)
            delta_seconds = 1.0 / float(self.scenario["simulation_hz"])
            dx = value["x"] - start["x"]
            dy = value["y"] - start["y"]
            distance = math.hypot(dx, dy)
            speed = distance / delta_seconds
            if self.scenario.get("walker_continuous_replay", False):
                # Follow the frozen path with velocity feedback. Never teleport
                # through a contact: the actual replay-error/collision gates
                # must detect blocked or diverging motion.
                if frame <= 0:
                    vx = vy = 0.0
                else:
                    current = actor_position(self.actor)
                    vx = dx / delta_seconds + 2.0 * (start['x'] - current['x'])
                    vy = dy / delta_seconds + 2.0 * (start['y'] - current['y'])
                    magnitude = math.hypot(vx, vy)
                    limit = max(0.2, speed * 1.25)
                    if magnitude > limit:
                        vx *= limit / magnitude
                        vy *= limit / magnitude
                magnitude = math.hypot(vx, vy)
                self.actor.apply_control(self.carla.WalkerControl(
                    direction=self.carla.Vector3D(
                        x=vx / magnitude if magnitude > 1e-6 else 0.0,
                        y=vy / magnitude if magnitude > 1e-6 else 0.0,
                        z=0.0),
                    speed=magnitude * _WALKER_ANIMATION_SPEED_SCALE,
                    jump=False))
                return
            direction = self.carla.Vector3D(
                x=dx / distance if distance > 1e-6 else math.cos(math.radians(value["yaw"])),
                y=dy / distance if distance > 1e-6 else math.sin(math.radians(value["yaw"])),
                z=0.0,
            )
            self.actor.set_transform(
                self.carla.Transform(
                    self.carla.Location(
                        x=start["x"], y=start["y"],
                        # Local repair: retain the physics-grounded root height,
                        # rather than resetting it to the reference bbox centre
                        # every substep. Gravity/contact still handle terrain.
                        z=(self.actor.get_location().z
                           if self.scenario.get("walker_grounded_replay", False)
                           else start["z"]),
                    ),
                    self.carla.Rotation(yaw=value["yaw"]),
                )
            )
            self.actor.apply_control(
                self.carla.WalkerControl(
                    direction=direction,
                    speed=speed * _WALKER_ANIMATION_SPEED_SCALE,
                    jump=False,
                )
            )
            return
        if self.is_vehicle:
            if self.continuous_vehicle is not None:
                self.continuous_vehicle.update(frame, substep, ticks_per_observation)
                return
            start_alpha = 0.0 if frame <= 0 else substep / ticks_per_observation
            start = interpolated_reference_phase(self.reference, frame, start_alpha)
            transform = self.actor.get_transform()
            position_error = math.sqrt(
                (transform.location.x - start["x"]) ** 2
                + (transform.location.y - start["y"]) ** 2
                + (transform.location.z - start["z"]) ** 2
            )
            if substep == 0 and position_error > 0.35:
                self.actor.set_transform(
                    self.carla.Transform(
                        self.carla.Location(
                            x=start["x"], y=start["y"], z=start["z"]
                        ),
                        self.carla.Rotation(yaw=value["yaw"]),
                    )
                )
            delta_seconds = 1.0 / float(self.scenario["simulation_hz"])
            velocity = self.carla.Vector3D(
                (value["x"] - start["x"]) / delta_seconds,
                (value["y"] - start["y"]) / delta_seconds,
                (value["z"] - start["z"]) / delta_seconds,
            )
            speed = math.hypot(velocity.x, velocity.y)
            if speed > 25.0:
                self.actor.set_transform(
                    self.carla.Transform(
                        self.carla.Location(
                            x=value["x"], y=value["y"], z=value["z"]
                        ),
                        self.carla.Rotation(yaw=value["yaw"]),
                    )
                )
                velocity = self.carla.Vector3D(0.0, 0.0, 0.0)
                speed = 0.0
            self.actor.set_target_velocity(velocity)
            self.actor.set_target_angular_velocity(
                self.carla.Vector3D(0.0, 0.0, 0.0)
            )
            yaw_error = (
                value["yaw"] - float(transform.rotation.yaw) + 180.0
            ) % 360.0 - 180.0
            self.actor.apply_control(
                self.carla.VehicleControl(
                    throttle=0.45 if speed > 0.1 else 0.0,
                    steer=max(-1.0, min(1.0, yaw_error / 35.0)),
                    brake=1.0 if speed <= 0.1 else 0.0,
                    hand_brake=False,
                )
            )
            return
        self.actor.set_transform(
            self.carla.Transform(
                self.carla.Location(x=value["x"], y=value["y"], z=value["z"]),
                self.carla.Rotation(yaw=value["yaw"]),
            )
        )


class ReplayActorDriver(ReplayTargetDriver):
    """Replay another private actor trajectory, such as a B3 distractor."""

    def __init__(
        self,
        client: Any,
        world: Any,
        actor: Any,
        scenario: dict[str, Any],
        reference: list[dict[str, Any]],
    ):
        TargetDriver.__init__(self, client, world, actor, scenario)
        self.carla = _carla()
        self.reference = scenario.get("walker_control_reference", reference)
        self.is_walker = str(actor.type_id).startswith("walker.")
        self.is_vehicle = str(actor.type_id).startswith("vehicle.") and str(
            actor.type_id
        ) != "vehicle.pano_uav"
        self.walker_spawn_z_offset = (
            float(scenario["target_spawn"]["z"])
            - float(self.reference[0]["position"]["z"])
            if self.is_walker
            else 0.0
        )
        self.walker_controller = None
        self.walker_started = False
        self.walker_route = [
            self.carla.Location(
                x=float(value["position"]["x"]),
                y=float(value["position"]["y"]),
                z=float(value["position"]["z"]) + self.walker_spawn_z_offset,
            )
            for value in reference[::20]
        ]
        if reference and (len(reference) - 1) % 20:
            value = reference[-1]
            self.walker_route.append(
                self.carla.Location(
                    x=float(value["position"]["x"]),
                    y=float(value["position"]["y"]),
                    z=float(value["position"]["z"]) + self.walker_spawn_z_offset,
                )
            )
        self.walker_route_index = 1 if len(self.walker_route) > 1 else 0
        # The V4 identity tasks deliberately give each distractor a different
        # audited route (including counterflow and later divergence).  Reusing
        # a locally generated natural-motion path here can collapse several
        # actors onto the same lane and defeats that protocol.  Replay the
        # supplied trajectory with the same pose-corrected wheel/gait controls
        # used for the target so actors remain animated without route drift.
        self.natural_motion = False
        self.continuous_vehicle = (
            ContinuousVehicle(actor, scenario.get('vehicle_control_reference', self.reference), scenario['simulation_hz'], self.carla, scenario.get('vehicle_control_config'))
            if self.is_vehicle and scenario.get('vehicle_motion_mode') == 'continuous_physics_v1' else None
        )
        self.vehicle_path = self.walker_route
        self.vehicle_route_index = 1 if len(self.vehicle_path) > 1 else 0
        self.vehicle_speed = max(1.0, float(scenario.get("target_speed_mps", 3.0)))
        if self.natural_motion and self.is_vehicle:
            waypoint = world.get_map().get_waypoint(
                actor.get_location(), project_to_road=True, lane_type=self.carla.LaneType.Driving
            )
            if waypoint is not None:
                generated_path = [waypoint.transform.location]
                for _ in range(200):
                    candidates = waypoint.next(4.0)
                    if not candidates:
                        break
                    waypoint = sorted(
                        candidates,
                        key=lambda item: (item.road_id, item.section_id, item.lane_id),
                    )[0]
                    generated_path.append(waypoint.transform.location)
                if len(generated_path) > 1:
                    self.vehicle_path = generated_path
                    self.vehicle_route_index = 1
        elif not self.is_walker and not self.is_vehicle:
            actor.set_simulate_physics(False)

    def begin_episode(self) -> None:
        if not self.natural_motion:
            return super().begin_episode()
        if self.is_walker:
            self.walker_started = True

    def update(self, frame: int, substep: int, ticks_per_observation: int) -> None:
        if not self.natural_motion:
            return super().update(frame, substep, ticks_per_observation)
        if self.is_walker and self.walker_started and self.walker_route:
            location = self.actor.get_location()
            target = self.walker_route[self.walker_route_index]
            dx = float(target.x) - float(location.x)
            dy = float(target.y) - float(location.y)
            distance = math.hypot(dx, dy)
            if distance < 1.0 and self.walker_route_index < len(self.walker_route) - 1:
                self.walker_route_index += 1
                target = self.walker_route[self.walker_route_index]
                dx = float(target.x) - float(location.x)
                dy = float(target.y) - float(location.y)
                distance = math.hypot(dx, dy)
            norm = max(distance, 1e-9)
            speed = max(0.5, float(self.scenario.get("target_speed_mps", 1.6)))
            self.actor.apply_control(
                self.carla.WalkerControl(
                    direction=self.carla.Vector3D(x=dx / norm, y=dy / norm, z=0.0),
                    speed=speed * 20.0,
                    jump=False,
                )
            )
        elif self.is_vehicle:
            self.vehicle_route_index = apply_vehicle_route_control(
                self.actor,
                self.vehicle_path,
                self.vehicle_route_index,
                self.vehicle_speed,
                self.carla,
            )


def create_target_driver(client: Any, world: Any, target: Any, scenario: dict[str, Any]) -> TargetDriver:
    kind = scenario["target_kind"]
    reference = scenario.get("reference_target_trajectory") or []
    if len(reference) >= int(scenario["max_observation_frames"]):
        # The materialized GT is the audited, deterministic motion contract.
        # Replay it in visualization too: WalkerControl/VehicleControl still
        # animates limbs and wheels, while the per-tick pose correction prevents
        # actors from becoming stuck on imperfect nav-mesh or physics seams.
        return ReplayTargetDriver(client, world, target, scenario)
    if kind == "human":
        return WalkerDriver(client, world, target, scenario)
    if kind == "uav":
        return AerialDriver(client, world, target, scenario)
    return VehicleDriver(client, world, target, scenario)


def configure_target_blueprint(blueprint: Any, scenario: dict[str, Any]) -> None:
    explicit = scenario.get("target_attributes") or {}
    randomizer = random.Random(int(scenario.get("appearance_seed", 0)))
    if str(blueprint.id).startswith("walker.") and blueprint.has_attribute("speed"):
        blueprint.set_attribute(
            "speed",
            str(max(3.2, float(scenario.get("target_speed_mps", 1.6)) * 2.0)),
        )
    if str(blueprint.id) == "vehicle.pano_uav":
        variants = list(blueprint.get_attribute("visual_variant").recommended_values)
        requested = explicit.get("visual_variant")
        blueprint.set_attribute(
            "visual_variant",
            str(requested or variants[randomizer.randrange(len(variants))]),
        )
        blueprint.set_attribute("control_protocol", "Pano-3T")
        blueprint.set_attribute("role_name", "b2_target")
        if blueprint.has_attribute("color_variant"):
            colors = list(blueprint.get_attribute("color_variant").recommended_values)
            requested_color = explicit.get("color_variant")
            blueprint.set_attribute(
                "color_variant",
                str(requested_color or colors[randomizer.randrange(len(colors))]),
            )
    for name in ("color", "driver_id"):
        if not blueprint.has_attribute(name):
            continue
        if name in explicit:
            blueprint.set_attribute(name, str(explicit[name]))
            continue
        values = list(blueprint.get_attribute(name).recommended_values)
        if values:
            blueprint.set_attribute(name, values[randomizer.randrange(len(values))])


def configure_camera_blueprint(
    blueprint: Any, panorama: dict[str, Any], observation_hz: float
) -> None:
    attributes = {
        "image_size_x": panorama.get("width", 1920),
        "image_size_y": panorama.get("height", 960),
        "sensor_tick": 1.0 / observation_hz,
        # CARLA's wide-angle backend derives its cubemap render mask from FOV.
        # A 90-degree FOV leaves five ERP faces unrendered even when the custom
        # panorama actor forces equirectangular output.
        "fov": 360.0,
        "longitude_offset": panorama.get("longitude_offset_deg", -90.0),
        "role_name": panorama.get("role_name", "pano_etrack"),
        "post_process_profile": panorama.get("post_process_profile", "Default"),
        "exposure_mode": panorama.get("exposure_mode", "manual"),
        "exposure_compensation": panorama.get("exposure_compensation", 1.25),
        "iso": panorama.get("iso", 100.0),
        "shutter_speed": panorama.get("shutter_speed", 80.0),
        "fstop": panorama.get("fstop", 4.0),
        "motion_blur_intensity": panorama.get("motion_blur_intensity", 0.0),
    }
    required = {
        "role_name",
        "exposure_mode",
        "exposure_compensation",
        "iso",
        "shutter_speed",
        "fstop",
    }
    missing = [name for name in required if not blueprint.has_attribute(name)]
    if missing:
        raise RuntimeError(f"panorama camera lacks exposure attributes: {missing}")
    for name, value in attributes.items():
        if blueprint.has_attribute(name):
            blueprint.set_attribute(name, str(value))


def configure_tracker_blueprint(blueprint: Any) -> None:
    attributes = {
        "role_name": "b2_tracker",
        "control_protocol": "Pano-3T",
        "visual_variant": "camera",
    }
    missing = [name for name in attributes if not blueprint.has_attribute(name)]
    if missing:
        raise RuntimeError(f"Pano UAV blueprint lacks required attributes: {missing}")
    for name, value in attributes.items():
        blueprint.set_attribute(name, value)


def mean_luminance_bgra(raw: bytes, width: int, height: int) -> float:
    from PIL import Image, ImageStat

    image = Image.frombytes("RGBA", (width, height), raw, "raw", "BGRA")
    return float(ImageStat.Stat(image.convert("L")).mean[0])


def linear_bgra_to_srgb(raw: bytes) -> bytes:
    """Encode the wide-angle sensor's linear BGRA output for model input."""
    return raw.translate(_LINEAR_TO_SRGB_LUT)


def erp_visible(world: Any, tracker: Any, target: Any) -> bool:
    origin = tracker.get_location()
    transform = target.get_transform()
    # The imported UAV skeletal meshes carry a large, invalid bounds-origin
    # offset (for example +31.5 m in Z) even though their rendered geometry is
    # centered on the actor root.  Using that asset offset makes visibility
    # rays probe empty sky.  UAV trajectory/metric semantics are actor-root
    # based, so use the root as the visual center as well.
    target_type = str(getattr(target, "type_id", ""))
    carla = _carla()
    if target_type == "vehicle.pano_uav":
        center = target.get_location()
        probe_points = [
            center,
            center + carla.Location(z=0.45),
            center + carla.Location(z=-0.45),
            center + carla.Location(x=0.65),
            center + carla.Location(x=-0.65),
            center + carla.Location(y=0.65),
            center + carla.Location(y=-0.65),
        ]
    else:
        bounds = target.bounding_box
        extent = bounds.extent
        local_center = bounds.location
        local_offsets = (
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.65 * float(extent.z)),
            (0.55 * float(extent.x), 0.0, 0.0),
            (-0.55 * float(extent.x), 0.0, 0.0),
            (0.0, 0.55 * float(extent.y), 0.0),
            (0.0, -0.55 * float(extent.y), 0.0),
        )
        probe_points = [
            transform.transform(
                carla.Location(
                    x=float(local_center.x) + dx,
                    y=float(local_center.y) + dy,
                    z=float(local_center.z) + dz,
                )
            )
            for dx, dy, dz in local_offsets
        ]

    # A full panorama sees the target when any meaningful part of its rendered
    # body is unobstructed.  A single centre ray is too brittle around railings,
    # foliage, traffic-light arms, and bus-stop posts, so test several points on
    # the target bounds.  Stop each ray before the dynamic actor itself.
    start_clearance = 0.6
    target_extent = target.bounding_box.extent
    target_clearance = 0.2 + min(
        2.0,
        max(
            float(target_extent.x),
            float(target_extent.y),
            float(target_extent.z),
        ),
    )
    for point in probe_points:
        delta = point - origin
        distance = max(
            math.sqrt(delta.x * delta.x + delta.y * delta.y + delta.z * delta.z),
            1e-9,
        )
        direction = carla.Vector3D(
            delta.x / distance, delta.y / distance, delta.z / distance
        )
        probe_distance = max(0.0, distance - start_clearance - target_clearance)
        if probe_distance <= 0.0:
            return True
        start = origin + direction * start_clearance
        if world.project_point(start, direction, probe_distance) is None:
            return True
    return False


def nearest_reference(scenario: dict[str, Any], frame: int) -> dict[str, float] | None:
    values = scenario.get("reference_tracker_trajectory", [])
    if not values:
        return None
    return values[min(frame, len(values) - 1)]["position"]


def public_policy_context(scenario: dict[str, Any]) -> dict[str, Any]:
    return {
        "protocol_version": scenario.get("protocol_version"),
        "scenario_id": scenario["scenario_id"],
        "task_id": scenario["task_id"],
        "instruction": scenario["instruction"],
        "action_space": scenario["action_space"],
        "yaw_rate_deg_s": 0.0,
        "panorama": scenario.get("panorama", {}),
        "observation_hz": scenario["observation_hz"],
        "max_observation_frames": scenario["max_observation_frames"],
    }


def public_result_scenario(scenario: dict[str, Any]) -> dict[str, Any]:
    """Return auditable episode metadata without private future ground truth."""
    public = public_policy_context(scenario)
    for key in (
        "map",
        "map_asset",
        "weather_id",
        "weather_parameters",
        "target_kind",
        "replicate",
        "split",
        "scenario_seed",
        "runtime_lock",
        "invalid_tolerance_frames",
    ):
        if key in scenario:
            public[key] = scenario[key]
    return public


def public_episode_record(record: dict[str, Any]) -> dict[str, Any]:
    """Remove evaluator-only world coordinates before persisting a frame log."""
    hidden = {"tracker_position", "target_position", "gt_tracker_position", "target_roll_deg", "target_yaw_deg", "actor_rolls_deg", "tracker_yaw_deg"}
    return {key: value for key, value in record.items() if key not in hidden}


def load_episode_world(client: Any, scenario: dict[str, Any], reload_world: bool) -> Any:
    """A formal independent episode starts from a newly loaded world."""
    if reload_world:
        return client.load_world(scenario['map_asset'])
    world = client.get_world()
    if world.get_map().name.rsplit('/', 1)[-1] != scenario['map_asset']:
        return client.load_world(scenario['map_asset'])
    return world


def run_episode(
    scenario: dict[str, Any],
    policy_spec: str,
    output: Path,
    host: str = "127.0.0.1",
    port: int = 2000,
    timeout_s: float = 30.0,
    overwrite: bool = False,
    save_frames: bool = False,
    save_video: bool = False,
    video_fps: float | None = None,
    save_private_comparison: bool = False,
    reload_world: bool = False,
) -> dict[str, Any]:
    carla = _carla()
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"refusing to overwrite {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True)
    (output / "public_scenario.json").write_text(
        json.dumps(public_result_scenario(scenario), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    client = carla.Client(host, port)
    client.set_timeout(timeout_s)
    world = load_episode_world(client, scenario, reload_world)
    original_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 1.0 / float(scenario["simulation_hz"])
    world.apply_settings(settings)
    world.set_pedestrians_seed(int(scenario.get("route_seed", 0)))
    weather = carla.WeatherParameters()
    for key, value in scenario["weather_parameters"].items():
        setattr(weather, key, float(value))
    world.set_weather(weather)

    actors: list[Any] = []
    target_driver: TargetDriver | None = None
    distractor_drivers: list[ReplayActorDriver] = []
    distractors: list[Any] = []
    image_queue: queue.Queue[Any] = queue.Queue(maxsize=4)
    collision_state = {"count": 0}
    target_collision_state: dict[str, Any] = {"count": 0, "events": []}
    distractor_collision_events: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    media_writer: EpisodeMediaWriter | None = None
    media_closed = False
    try:
        library = world.get_blueprint_library()
        tracker_bp = library.find("vehicle.pano_uav")
        camera_bp = library.find("sensor.camera.panorama")
        target_bp = library.find(scenario["target_blueprint"])
        configure_tracker_blueprint(tracker_bp)
        configure_target_blueprint(target_bp, scenario)
        tracker = world.spawn_actor(tracker_bp, make_transform(carla, scenario["tracker_spawn"]))
        target = spawn_actor_with_vertical_retry(
            world, target_bp, make_transform(carla, scenario["target_spawn"])
        )
        actors.extend([tracker, target])
        for replay_index, replay in enumerate(scenario.get("distractor_replays", [])):
            blueprint = library.find(replay["blueprint"])
            replay_appearance = dict(scenario)
            replay_appearance["appearance_seed"] = int(
                scenario.get("appearance_seed", 0)
            ) + replay_index + 1
            replay_appearance["target_attributes"] = replay.get("target_attributes", {})
            configure_target_blueprint(blueprint, replay_appearance)
            try:
                distractor = spawn_actor_with_vertical_retry(
                    world, blueprint, make_transform(carla, replay["spawn"])
                )
            except RuntimeError as error:
                raise RuntimeError(
                    "distractor spawn failed for "
                    f"index={replay_index}, blueprint={replay['blueprint']}, "
                    f"spawn={replay['spawn']}"
                ) from error
            actors.append(distractor)
            distractors.append(distractor)
            distractor_drivers.append(
                ReplayActorDriver(
                    client,
                    world,
                    distractor,
                    {
                        **scenario,
                        "vehicle_control_reference": replay.get("vehicle_control_reference", replay["trajectory"]),
                        "walker_control_reference": replay.get("walker_control_reference", replay["trajectory"]),
                        "target_speed_mps": replay.get(
                            "target_speed_mps", scenario.get("target_speed_mps", 3.0)
                        ),
                    },
                    replay["trajectory"],
                )
            )

        target_driver = create_target_driver(client, world, target, scenario)

        panorama = scenario.get("panorama", {})
        configure_camera_blueprint(
            camera_bp, panorama, float(scenario["observation_hz"])
        )
        camera = world.spawn_actor(camera_bp, carla.Transform(), attach_to=tracker)
        actors.append(camera)

        def on_image(image: Any) -> None:
            try:
                image_queue.put_nowait(image)
            except queue.Full:
                try:
                    image_queue.get_nowait()
                except queue.Empty:
                    pass
                image_queue.put_nowait(image)

        camera.listen(on_image)
        ticks_per_observation = int(scenario["simulation_hz"] // scenario["observation_hz"])
        if ticks_per_observation * int(scenario["observation_hz"]) != int(scenario["simulation_hz"]):
            raise ValueError("simulation_hz must be divisible by observation_hz")
        for _ in range(int(panorama.get("warmup_observations", 3))):
            for substep in range(ticks_per_observation):
                target_driver.update(0, substep, ticks_per_observation)
                for distractor_driver in distractor_drivers:
                    distractor_driver.update(0, substep, ticks_per_observation)
                apply_tracker_command(
                    client,
                    carla,
                    tracker,
                    (0.0, 0.0, 0.0),
                    float(scenario["tracker_spawn"].get("yaw", 0.0)),
                )
                world.tick()
            warmup_image = image_queue.get(timeout=timeout_s)
        # A 10 Hz sensor need not start on the third physics tick after spawn.
        # Align while the tracker is stationary, BEFORE episode clocks begin.
        # Then select the image with the exact state snapshot frame, never stale.
        phase_before = dict(world_frame=int(world.get_snapshot().frame), image_frame=int(warmup_image.frame))
        expected = int(warmup_image.frame)
        current = int(world.get_snapshot().frame)
        while expected <= current:
            expected += ticks_per_observation
        phase_alignment_ticks = expected-current
        for _ in range(phase_alignment_ticks):
            target_driver.update(0, ticks_per_observation-1, ticks_per_observation)
            for driver in distractor_drivers:
                driver.update(0, ticks_per_observation-1, ticks_per_observation)
            apply_tracker_command(client, carla, tracker, (0.,0.,0.), float(scenario['tracker_spawn'].get('yaw',0.)))
            world.tick()
        while True:
            warmup_image=image_queue.get(timeout=timeout_s)
            if int(warmup_image.frame)>=expected:break
        if int(warmup_image.frame)!=int(world.get_snapshot().frame):
            raise RuntimeError(f'Camera phase cannot align: image={warmup_image.frame}, state={world.get_snapshot().frame}, before={phase_before}')
        (output/'camera_phase_alignment.json').write_text(json.dumps(dict(before=phase_before,extra_stationary_warmup_ticks=phase_alignment_ticks,aligned_frame=int(warmup_image.frame))),encoding='utf8')
        target_driver.begin_episode()
        for distractor_driver in distractor_drivers:
            distractor_driver.begin_episode()
        collision_bp = library.find("sensor.other.collision")
        collision = world.spawn_actor(collision_bp, carla.Transform(), attach_to=tracker)
        actors.append(collision)
        collision.listen(lambda event: collision_state.__setitem__("count", collision_state["count"] + 1))
        target_collision = world.spawn_actor(
            collision_bp, carla.Transform(), attach_to=target
        )
        actors.append(target_collision)
        def on_target_collision(event: Any) -> None:
            other_actor_type = str(getattr(event.other_actor, "type_id", ""))
            # Ground actors legitimately remain in contact with the road or
            # sidewalk while walking/driving.  Keep the target collision metric
            # for actual obstacles instead of counting normal support contact.
            if other_actor_type in {"static.road", "static.sidewalk"}:
                return
            target_collision_state["count"] += 1
            target_collision_state["events"].append(
                {
                    "world_frame": int(event.frame),
                    "other_actor_type": other_actor_type,
                }
            )

        target_collision.listen(on_target_collision)
        for actor_index, actor in enumerate(distractors, start=1):
            sensor = world.spawn_actor(collision_bp, carla.Transform(), attach_to=actor)
            actors.append(sensor)
            def on_distractor_contact(event: Any, index: int = actor_index) -> None:
                other = str(event.other_actor.type_id)
                if other not in ('static.road', 'static.sidewalk'):
                    distractor_collision_events.append(dict(actor=index, other=other, frame=int(event.frame)))
            sensor.listen(on_distractor_contact)

        policy = load_policy(policy_spec)
        # Reset is deferred until the actual observation-frame-zero annotation exists.
        action = (0.0, 0.0, 0.0)
        tracker_yaw = float(scenario["tracker_spawn"].get("yaw", 0.0))
        initial_world_velocity = requested_initial_velocity(scenario)
        action = world_to_body(initial_world_velocity, tracker_yaw)
        initial_world_frame = int(world.get_snapshot().frame)
        initial_position_before_hold = vector(tracker.get_location())
        visualization_controller = None
        if os.environ.get("PANO_VISUALIZATION_MODE") == "1":
            visualization_controller = OnlineTrackerController(
                kind=scenario["target_kind"],
                task_id=scenario["task_id"],
                observation_hz=float(scenario["observation_hz"]),
                desired_distance_m=float(scenario["desired_distance_m"]),
                tracker_position=vector(tracker.get_location()),
                target_position=actor_position(target),
                target_velocity=vector(target.get_velocity()),
                safe_altitude_profile=[
                    float(row["position"]["z"])
                    for row in scenario.get("reference_tracker_trajectory", [])
                ],
            )
        first_frame_luminance: float | None = None

        from .termination import FirstFailure, annotate_summary
        terminal = FirstFailure(scenario)
        log_path = output / "episode_log.jsonl"
        with log_path.open("w", encoding="utf-8", newline="\n") as log:
            for frame in range(int(scenario["max_observation_frames"])):
                for substep in range(ticks_per_observation):
                    target_driver.update(frame, substep, ticks_per_observation)
                    for distractor_driver in distractor_drivers:
                        distractor_driver.update(frame, substep, ticks_per_observation)
                    apply_tracker_command(client, carla, tracker, action, tracker_yaw)
                    world.tick()
                expected_frame=int(world.get_snapshot().frame)
                while True:
                    image = image_queue.get(timeout=timeout_s)
                    if int(image.frame)>=expected_frame:break
                if expected_frame!=int(image.frame):
                    raise RuntimeError(f'Current ERP is not synchronized: image={image.frame}, state={expected_frame}')
                image_bgra = linear_bgra_to_srgb(bytes(image.raw_data))
                if first_frame_luminance is None:
                    first_frame_luminance = mean_luminance_bgra(
                        image_bgra, int(image.width), int(image.height)
                    )
                if media_writer is None and (save_frames or save_video):
                    media_writer = EpisodeMediaWriter(
                        output=output,
                        width=int(image.width),
                        height=int(image.height),
                        fps=(
                            float(video_fps)
                            if video_fps is not None
                            else float(scenario["observation_hz"])
                        ),
                        save_frames=save_frames,
                        save_video=save_video,
                    )
                if media_writer is not None:
                    media_writer.write(image, frame, raw_bgra=image_bgra)
                velocity = tracker.get_velocity()
                if frame == 0:
                    initial_evidence = verify_first_observation(scenario, vector(velocity))
                    if int(image.frame) - initial_world_frame != ticks_per_observation:
                        raise RuntimeError('Initial condition must not add extra simulator ticks')
                    initial_evidence.update(world_frame_before_hold=initial_world_frame,
                        world_frame_at_first_observation=int(image.frame),
                        position_before_hold=initial_position_before_hold,
                        position_at_first_observation=vector(tracker.get_location()),
                        target_measured_velocity_at_first_observation=vector(target.get_velocity()))
                    (output/'initial_velocity_evidence.json').write_text(json.dumps(initial_evidence, indent=2), encoding='utf-8')
                observation = {
                    "frame": frame,
                    "timestamp_s": float(image.timestamp),
                    "instruction": scenario["instruction"],
                    "image_bgra": image_bgra,
                    "width": int(image.width),
                    "height": int(image.height),
                    "state": {"velocity_world_mps": vector(velocity), "velocity_body_mps": dict(zip("xyz", world_to_body(vector(velocity), tracker_yaw))), "yaw_rate_deg_s": 0.0},
                }
                if frame == 0:
                    from .target_initialization import initialize
                    initialization = initialize(camera, target, scenario, int(image.width), int(image.height), output, image_bgra, int(image.frame))
                    policy.reset(dict(public_policy_context(scenario), instruction=initialization['instruction'], initial_target=initialization['initial_target'], target_kind=scenario['target_kind'], initial_frame_jpeg_b64=base64.b64encode((output/'initial_frame.jpg').read_bytes()).decode('ascii')))
                observation.update(instruction=initialization['instruction'], initial_target=initialization['initial_target'])
                tracker_position = vector(tracker.get_location())
                target_position = actor_position(target)
                start = time.perf_counter()
                raw_action = policy.act(observation)
                if int(world.get_snapshot().frame)!=int(image.frame):
                    raise RuntimeError('Simulator advanced while waiting for model inference')
                action = normalize_action(raw_action, float(scenario.get("max_tracker_speed_mps", 6.0)))
                with (output/'diagnostic_actions.jsonl').open('a', encoding='utf-8') as action_log:
                    action_log.write(json.dumps(dict(frame=frame, raw_action=raw_action,
                        executed=list(action), own_velocity=observation['state']['velocity_body_mps']))+'\n')
                if visualization_controller is not None:
                    reference = scenario.get("reference_tracker_trajectory", [])
                    if reference:
                        action = world_to_body(
                            planned_tracker_command(
                                reference,
                                frame,
                                tracker_position,
                                float(scenario["observation_hz"]),
                                float(scenario.get("max_tracker_speed_mps", 6.0)),
                            ),
                            tracker_yaw,
                        )
                    else:
                        action = world_to_body(
                            visualization_controller.step(
                                frame,
                                tracker_position,
                                target_position,
                                vector(target.get_velocity()),
                            ),
                            tracker_yaw,
                        )
                latency = time.perf_counter() - start
                distance = math.sqrt(sum((tracker_position[key] - target_position[key]) ** 2 for key in "xyz"))
                target_reference = scenario.get("reference_target_trajectory", [])
                target_gt_position = (
                    target_reference[min(frame, len(target_reference) - 1)]["position"]
                    if target_reference
                    else None
                )
                target_replay_error = (
                    math.sqrt(
                        sum(
                            (target_position[key] - float(target_gt_position[key])) ** 2
                            for key in "xyz"
                        )
                    )
                    if target_gt_position
                    else None
                )
                distractor_distances = [
                    math.sqrt(
                        sum(
                            (tracker_position[key] - actor_position(actor)[key]) ** 2
                            for key in "xyz"
                        )
                    )
                    for actor in distractors
                ]
                row = {
                    "frame": frame,
                    "world_frame": int(image.frame),
                    "tracker_position": tracker_position,
                    "target_position": target_position,
                    "target_roll_deg": float(target.get_transform().rotation.roll),
                    "target_yaw_deg": float(target.get_transform().rotation.yaw),
                    "actor_rolls_deg": [float(actor.get_transform().rotation.roll) for actor in [target, *distractors]],
                    "tracker_yaw_deg": float(tracker.get_transform().rotation.yaw),
                    "gt_tracker_position": nearest_reference(scenario, frame),
                    "target_distance_m": distance,
                    "target_replay_error_m": target_replay_error,
                    "nearest_distractor_distance_m": (
                        min(distractor_distances) if distractor_distances else None
                    ),
                    "target_is_closest_candidate": (
                        distance <= min(distractor_distances)
                        if distractor_distances
                        else None
                    ),
                    "erp_visible": erp_visible(world, tracker, target),
                    "correct_target": True,
                    "collision": collision_state["count"] > 0,
                    "collision_count": collision_state["count"],
                    "target_collision_count": target_collision_state["count"],
                    "action_body_mps": {"vx": action[0], "vy": action[1], "vz": action[2]},
                    "yaw_rate_deg_s": 0.0,
                    "inference_latency_s": latency,
                }
                assert policy.last_receipt['initialization_sha256'] == initialization['initialization_sha256']
                row.update(initialization_sha256=initialization['initialization_sha256'], policy_input_image_sha256=policy.last_receipt['input_image_sha256'], policy_input_frame=policy.last_receipt['input_frame'])
                records.append(row)
                log.write(json.dumps(public_episode_record(row), sort_keys=True) + "\n")
                log.flush()
                receipt = policy.last_receipt
                with (output/'model_receipts.jsonl').open('a',encoding='utf-8') as receipt_log:
                    receipt_log.write(json.dumps(dict(frame=frame,model_latency_s=receipt['model_latency_s'],
                        predicted_velocities_mps=receipt['predicted_velocities_mps'],
                        history=receipt.get('history'),history_indices=receipt.get('history_indices')))+'\n')
                live=dict(frame=frame,horizon=scenario['max_observation_frames'],distance_m=distance,
                          model_latency_s=receipt['model_latency_s'],updated=time.time())
                temp=output/'live.json.tmp';temp.write_text(json.dumps(live),encoding='utf-8');temp.replace(output/'live.json')
                if terminal.update(row):
                    break
        summary = annotate_summary(evaluate_episode(records, scenario), scenario)
        summary.update(initialization_group=scenario['tracker_initialization']['group'],
            initialization_schema=scenario['tracker_initialization']['schema'],
            initialization_seed=scenario['tracker_initialization']['selection_seed'],
            initial_velocity_evidence=initial_evidence, expert_warmup_frames=0,
            model_control_from_observation=0)
        replay_errors = [
            float(row["target_replay_error_m"])
            for row in records
            if row["target_replay_error_m"] is not None
        ]
        summary["target_replay_error_mean_m"] = (
            sum(replay_errors) / len(replay_errors) if replay_errors else None
        )
        summary["target_replay_error_max_m"] = (
            max(replay_errors) if replay_errors else None
        )
        summary["measured_tracker_yaw_range_deg"] = max(row["tracker_yaw_deg"] for row in records)-min(row["tracker_yaw_deg"] for row in records)
        summary["first_frame_mean_luminance"] = first_frame_luminance
        summary["scenario_sha256"] = hashlib.sha256(json.dumps(scenario, sort_keys=True).encode()).hexdigest()
        summary['world_reloaded_before_episode'] = reload_world
        summary["vehicle_motion_mode"] = scenario.get("vehicle_motion_mode", "legacy_pose_corrected")
        summary["motion_revision"] = scenario.get("motion_revision")
        if scenario.get('local_repair',{}).get('review_repair'):
            summary['review_repair'] = scenario['local_repair']['review_repair']
            summary['review_route_coverage'] = scenario.get('review_route_coverage')
        if scenario.get("motion_revision"):
            from .trailing_reference import motion_audit
            actual_target = [{"position": row["target_position"], "yaw_deg": scenario["reference_target_trajectory"][i].get("yaw_deg", 0)} for i, row in enumerate(records)]
            actual_tracker = [{"position": row["tracker_position"], "yaw_deg": row['tracker_yaw_deg']} for row in records]
            summary["actual_following_audit"] = motion_audit(actual_target, actual_tracker, float(scenario["observation_hz"]))
        summary["walker_animation_speed_scale"] = (
            _WALKER_ANIMATION_SPEED_SCALE
            if scenario["target_kind"] == "human"
            else None
        )
        target_steps = [
            math.sqrt(
                sum(
                    (
                        float(records[index]["target_position"][axis])
                        - float(records[index - 1]["target_position"][axis])
                    )
                    ** 2
                    for axis in "xyz"
                )
            )
            for index in range(1, len(records))
        ]
        stalled = [step < 0.015 for step in target_steps]
        longest_stall = 0
        current_stall = 0
        for value in stalled:
            current_stall = current_stall + 1 if value else 0
            longest_stall = max(longest_stall, current_stall)
        if scenario['target_kind'] == 'vehicle':
            from .vehicle_quality import vehicle_roll_audit
            summary['vehicle_roll_audit'] = vehicle_roll_audit(
                [{'roll': row['target_roll_deg']} for row in records], float(scenario['observation_hz']))
        from .vehicle_quality import fleet_roll_audit
        blueprints = [scenario['target_blueprint']] + [r['blueprint'] for r in scenario.get('distractor_replays', [])]
        summary['fleet_roll_audit'] = fleet_roll_audit(
            [[{'roll': row['actor_rolls_deg'][i]} for row in records] for i in range(len(blueprints))],
            blueprints, float(scenario['observation_hz']))
        summary["target_collision_count"] = target_collision_state["count"]
        summary["target_collision_events"] = target_collision_state["events"][:20]
        summary['distractor_collision_count'] = len(distractor_collision_events)
        summary['distractor_collision_events'] = distractor_collision_events[:100]
        summary["target_distance_travelled_m"] = sum(target_steps)
        summary["target_stalled_frame_count"] = sum(stalled)
        summary["target_longest_stall_s"] = longest_stall / float(
            scenario["observation_hz"]
        )
        summary["camera_warmup_observations"] = int(
            panorama.get("warmup_observations", 3)
        )
        if distractors:
            closest = [
                bool(row["target_is_closest_candidate"])
                for row in records
                if row["target_is_closest_candidate"] is not None
            ]
            summary["b3_target_closest_rate"] = (
                sum(closest) / len(closest) if closest else None
            )
            summary["b3_distractor_count"] = len(distractors)
        if save_private_comparison:
            private_rows = [
                {
                    "frame": row["frame"],
                    "model_tracker_position": row["tracker_position"],
                    "gt_tracker_position": row["gt_tracker_position"],
                    "target_position": row["target_position"],
                    "target_roll_deg": row["target_roll_deg"],
                    "target_yaw_deg": row["target_yaw_deg"],
                    "target_distance_m": row["target_distance_m"],
                    "nearest_distractor_distance_m": row[
                        "nearest_distractor_distance_m"
                    ],
                }
                for row in records
            ]
            (output / "PRIVATE_gt_comparison.json").write_text(
                json.dumps(private_rows, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        if media_writer is not None:
            summary["media"] = media_writer.close()
            media_closed = True
        (output / "episode_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return summary
    finally:
        if media_writer is not None and not media_closed:
            media_writer.abort()
        if target_driver is not None:
            target_driver.close()
        for actor in reversed(actors):
            try:
                actor.stop()
            except (AttributeError, RuntimeError):
                pass
            try:
                actor.destroy()
            except RuntimeError:
                pass
        try:
            world.apply_settings(original_settings)
        except RuntimeError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", type=Path)
    parser.add_argument("--policy", default="pano_eval.remote_policy:http_policy")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--save-frames", action="store_true")
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--reload-world", action="store_true", help="Reset the map even when it matches the preceding episode")
    parser.add_argument(
        "--video-fps",
        type=float,
        help="encoded playback FPS; defaults to the observation rate",
    )
    parser.add_argument(
        "--save-private-comparison",
        action="store_true",
        help="write model/GT world coordinates locally; never expose this file to a policy",
    )
    args = parser.parse_args()
    scenario = load_scenario(args.scenario)
    print(
        json.dumps(
            run_episode(
                scenario,
                args.policy,
                args.output,
                args.host,
                args.port,
                args.timeout,
                args.overwrite,
                args.save_frames,
                args.save_video,
                args.video_fps,
                args.save_private_comparison,
                args.reload_world,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
