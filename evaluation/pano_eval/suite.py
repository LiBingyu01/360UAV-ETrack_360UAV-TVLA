from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .carla_runner import load_scenario, run_episode


def load_manifest(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    scenario_ids = [row["scenario_id"] for row in rows]
    if len(scenario_ids) != len(set(scenario_ids)):
        raise ValueError("manifest contains duplicate scenario_id values")
    return rows


def index_scenarios(root: Path) -> dict[str, Path]:
    indexed: dict[str, Path] = {}
    for path in sorted(root.rglob("*.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        scenario_id = value.get("scenario_id")
        if not scenario_id:
            continue
        if scenario_id in indexed:
            raise ValueError(f"duplicate materialized scenario {scenario_id}")
        indexed[scenario_id] = path
    return indexed


def completed_summary(path: Path, scenario_id: str) -> bool:
    if not path.is_file():
        return False
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        summary.get("scenario_id") == scenario_id
        and summary.get("frames_recorded") == summary.get("expected_frames")
    )


def validate_suite_inputs(
    manifest_rows: list[dict[str, Any]], scenarios: dict[str, Path], require_all: bool
) -> list[tuple[dict[str, Any], Path]]:
    manifest_ids = {row["scenario_id"] for row in manifest_rows}
    extras = sorted(set(scenarios) - manifest_ids)
    if extras:
        raise ValueError(f"scenario directory contains ids outside the manifest: {extras[:5]}")
    missing = [row["scenario_id"] for row in manifest_rows if row["scenario_id"] not in scenarios]
    if require_all and missing:
        raise ValueError(f"missing {len(missing)} materialized scenarios; first={missing[0]}")
    selected = []
    for row in manifest_rows:
        path = scenarios.get(row["scenario_id"])
        if path is None:
            continue
        scenario = load_scenario(path)
        for field in ("map", "weather_id", "task_id", "target_kind"):
            if scenario.get(field) != row.get(field):
                raise ValueError(
                    f"{row['scenario_id']} differs from manifest for {field}: "
                    f"{scenario.get(field)!r} != {row.get(field)!r}"
                )
        selected.append((row, path))
    return selected


def write_status(path: Path, status: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_suite(
    manifest: Path,
    scenario_dir: Path,
    output: Path,
    policy_spec: str,
    host: str = "127.0.0.1",
    port: int = 2000,
    timeout_s: float = 30.0,
    require_all: bool = True,
    continue_on_error: bool = False,
) -> dict[str, Any]:
    rows = load_manifest(manifest)
    selected = validate_suite_inputs(rows, index_scenarios(scenario_dir), require_all)
    output.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any] = {
        "manifest": str(manifest.resolve()),
        "planned": len(rows),
        "selected": len(selected),
        "completed": [],
        "skipped_complete": [],
        "failed": [],
    }
    status_path = output / "suite_status.json"
    for row, scenario_path in selected:
        scenario_id = row["scenario_id"]
        episode_output = output / scenario_id
        summary_path = episode_output / "episode_summary.json"
        if completed_summary(summary_path, scenario_id):
            status["skipped_complete"].append(scenario_id)
            write_status(status_path, status)
            continue
        if episode_output.exists():
            message = "incomplete output exists; move or remove it before retrying"
            status["failed"].append({"scenario_id": scenario_id, "error": message})
            write_status(status_path, status)
            if not continue_on_error:
                raise FileExistsError(f"{episode_output}: {message}")
            continue
        try:
            scenario = load_scenario(scenario_path)
            run_episode(
                scenario,
                policy_spec,
                episode_output,
                host=host,
                port=port,
                timeout_s=timeout_s,
            )
            status["completed"].append(scenario_id)
        except Exception as error:
            status["failed"].append(
                {"scenario_id": scenario_id, "error": f"{type(error).__name__}: {error}"}
            )
            write_status(status_path, status)
            if not continue_on_error:
                raise
        write_status(status_path, status)
    status["ok"] = not status["failed"] and (
        len(status["completed"]) + len(status["skipped_complete"]) == len(selected)
    )
    write_status(status_path, status)
    return status


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario_dir", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()
    status = run_suite(
        args.manifest,
        args.scenario_dir,
        args.output,
        args.policy,
        args.host,
        args.port,
        args.timeout,
        require_all=not args.allow_partial,
        continue_on_error=args.continue_on_error,
    )
    print(json.dumps(status, sort_keys=True))
    raise SystemExit(0 if status["ok"] else 1)


if __name__ == "__main__":
    main()
