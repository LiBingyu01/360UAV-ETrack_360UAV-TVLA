from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def stable_seed(*parts: object) -> int:
    value = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "big")


def target_label(kind: str) -> str:
    return {"human": "person", "vehicle": "vehicle"}[kind]


def generate_rows(
    benchmark: dict[str, Any],
    tasks: dict[str, Any],
    weathers: dict[str, Any],
) -> Iterable[dict[str, Any]]:
    weather_ids = list(weathers)
    repetitions = int(benchmark["episodes_per_map_task_target"])
    for map_index, map_name in enumerate(benchmark["maps"]):
        for task_index, task_id in enumerate(benchmark["tasks"]):
            task = tasks[task_id]
            for target_index, kind in enumerate(benchmark["target_kinds"]):
                compatible = kind in task["compatible_targets"]
                for replicate in range(repetitions):
                    # Across the eight task indices, every weather appears once
                    # for each map/target/replicate block. Each individual cell
                    # receives six distinct weather profiles.
                    weather_index = (
                        task_index
                        + 2 * map_index
                        + 3 * target_index
                        + replicate
                    ) % len(weather_ids)
                    weather_id = weather_ids[weather_index]
                    scenario_id = (
                        f"{map_name}_{task_id}_{kind}_{weather_id}_"
                        f"r{replicate:02d}"
                    )
                    seed = stable_seed(benchmark["protocol_version"], scenario_id)
                    instruction_template = task.get("instruction")
                    yield {
                            "protocol_version": benchmark["protocol_version"],
                            "scenario_id": scenario_id,
                            "split": benchmark["split"],
                            "map": map_name,
                            "map_asset": f"{map_name}_Opt",
                            "weather_id": weather_id,
                            "weather_parameters": weathers[weather_id],
                            "task_id": task_id,
                            "task_name": task.get("name"),
                            "task_status": task["status"],
                            "target_kind": kind,
                            "target_compatible": compatible,
                            "instruction": (
                                instruction_template.format(target=target_label(kind))
                                if instruction_template and compatible
                                else None
                            ),
                            "replicate": replicate,
                            "weather_assignment": benchmark[
                                "weather_assignment"
                            ],
                            "scenario_seed": seed,
                            "spawn_seed": stable_seed(seed, "spawn"),
                            "route_seed": stable_seed(seed, "route"),
                            "appearance_seed": stable_seed(seed, "appearance"),
                            "simulation_hz": benchmark["simulation_hz"],
                            "observation_hz": benchmark["observation_hz"],
                            "max_observation_frames": benchmark[
                                "max_observation_frames"
                            ],
                            "invalid_tolerance_frames": benchmark[
                                "invalid_tolerance_frames"
                            ],
                            "action_space": benchmark["action_space"],
                            "yaw_rate_deg_s": benchmark["yaw_rate_deg_s"],
                            "panorama": benchmark["panorama"],
                            "runtime_lock": benchmark["runtime_lock"],
                            "materialized": False,
                            "gt_source": None,
                        }


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            count += 1
    return count


def write_index_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    fields = (
        "scenario_id",
        "map",
        "task_id",
        "task_name",
        "task_status",
        "target_kind",
        "target_compatible",
        "weather_id",
        "replicate",
        "scenario_seed",
        "materialized",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def generate(
    output_dir: Path, config_dir: Path = PACKAGE_ROOT / "configs"
) -> dict[str, Any]:
    benchmark = load_json(config_dir / "benchmark.json")
    tasks = load_json(config_dir / "tasks.json")
    weathers = load_json(config_dir / "weather_profiles.json")
    rows = list(generate_rows(benchmark, tasks, weathers))
    full_path = output_dir / "full_protocol.jsonl"
    full_count = write_jsonl(full_path, rows)
    write_index_csv(output_dir / "full_protocol.csv", rows)
    runnable = [
        row
        for row in rows
        if row["task_status"].startswith("implemented_") and row["target_compatible"]
    ]
    implemented_path = output_dir / "implemented_protocol.jsonl"
    runnable_count = write_jsonl(implemented_path, runnable)
    write_index_csv(output_dir / "implemented_protocol.csv", runnable)
    core96 = [
        row
        for row in rows
        if row["target_kind"] in tasks[row["task_id"]].get("core96_targets", [])
    ]
    core96_path = output_dir / "core96_protocol.jsonl"
    core96_count = write_jsonl(core96_path, core96)
    write_index_csv(output_dir / "core96_protocol.csv", core96)
    summary = {
        "full_protocol": full_count,
        "implemented_compatible_protocol": runnable_count,
        "core96_protocol": core96_count,
        "definition_required": sum(
            row["task_status"] == "definition_required" for row in rows
        ),
        "incompatible_target_cells": sum(
            row["task_status"].startswith("implemented_")
            and not row["target_compatible"]
            for row in rows
        ),
        "full_protocol_sha256": hashlib.sha256(full_path.read_bytes()).hexdigest(),
        "implemented_protocol_sha256": hashlib.sha256(
            implemented_path.read_bytes()
        ).hexdigest(),
        "core96_protocol_sha256": hashlib.sha256(core96_path.read_bytes()).hexdigest(),
    }
    (output_dir / "manifest_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir", type=Path, default=PACKAGE_ROOT / "manifests"
    )
    parser.add_argument("--config-dir", type=Path, default=PACKAGE_ROOT / "configs")
    args = parser.parse_args()
    print(json.dumps(generate(args.output_dir, args.config_dir), sort_keys=True))


if __name__ == "__main__":
    main()
