from __future__ import annotations

import importlib
from typing import Any, Protocol


class Policy(Protocol):
    def reset(self, scenario: dict[str, Any]) -> None: ...

    def act(self, observation: dict[str, Any]) -> Any: ...


class ZeroPolicy:
    def reset(self, scenario: dict[str, Any]) -> None:
        self.scenario_id = scenario["scenario_id"]

    def act(self, observation: dict[str, Any]) -> dict[str, float]:
        return {"vx": 0.0, "vy": 0.0, "vz": 0.0}


def zero_policy() -> ZeroPolicy:
    return ZeroPolicy()


def load_policy(spec: str) -> Policy:
    if ":" not in spec:
        raise ValueError("policy must use module:factory syntax")
    module_name, factory_name = spec.split(":", 1)
    factory = getattr(importlib.import_module(module_name), factory_name)
    policy = factory()
    if not hasattr(policy, "reset") or not hasattr(policy, "act"):
        raise TypeError("policy must provide reset(scenario) and act(observation)")
    return policy


def normalize_action(value: Any, max_speed_mps: float) -> tuple[float, float, float]:
    if isinstance(value, dict):
        action = (float(value["vx"]), float(value["vy"]), float(value["vz"]))
    else:
        action = tuple(float(item) for item in value)
        if len(action) != 3:
            raise ValueError("Pano-3T policy must return exactly three actions")
    speed = sum(component * component for component in action) ** 0.5
    if speed > max_speed_mps:
        scale = max_speed_mps / speed
        action = tuple(component * scale for component in action)
    return action

