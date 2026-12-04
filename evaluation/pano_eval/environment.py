from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .manifest import PACKAGE_ROOT, load_json


def _check(name: str, ok: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "ok": bool(ok), "detail": detail}


def _gpu_detail() -> str:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return "nvidia-smi not found"
    result = subprocess.run(
        [executable, "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True,
        check=False,
        text=True,
        timeout=10,
    )
    return result.stdout.strip() or result.stderr.strip() or f"exit={result.returncode}"


def inspect_environment(
    host: str,
    port: int,
    timeout_s: float,
    benchmark_path: Path = PACKAGE_ROOT / "configs" / "benchmark.json",
) -> dict[str, Any]:
    benchmark = load_json(benchmark_path)
    lock = benchmark["runtime_lock"]
    checks = [
        _check(
            "operating_system",
            platform.system() in {"Windows", "Linux"},
            platform.platform(),
        ),
        _check(
            "python",
            sys.version_info >= (3, 10),
            platform.python_version(),
        ),
    ]
    gpu = _gpu_detail()
    checks.append(_check("nvidia_gpu", "NVIDIA" in gpu, gpu))

    try:
        import carla
    except ImportError as error:
        checks.append(_check("carla_python_api", False, str(error)))
        return {"ok": False, "checks": checks}

    checks.append(_check("carla_python_api", True, getattr(carla, "__file__", "imported")))
    try:
        client = carla.Client(host, port)
        client.set_timeout(timeout_s)
        server_version = str(client.get_server_version())
        client_version = str(client.get_client_version())
        checks.append(_check("carla_connection", True, f"{host}:{port}"))
        expected_version = str(lock["carla_version"])
        checks.append(
            _check(
                "carla_version",
                expected_version in server_version and expected_version in client_version,
                f"client={client_version}, server={server_version}, expected={expected_version}",
            )
        )
        world = client.get_world()
        library = world.get_blueprint_library()
        blueprint_ids = {blueprint.id for blueprint in library}
        required_blueprints = set(lock["custom_blueprints"])
        missing_blueprints = sorted(required_blueprints - blueprint_ids)
        checks.append(
            _check(
                "custom_blueprints",
                not missing_blueprints,
                "present" if not missing_blueprints else f"missing={missing_blueprints}",
            )
        )
        available_maps = {Path(value).name.removesuffix("_Opt") for value in client.get_available_maps()}
        required_maps = set(benchmark["maps"])
        missing_maps = sorted(required_maps - available_maps)
        checks.append(
            _check(
                "unseen_maps",
                not missing_maps,
                "present" if not missing_maps else f"missing={missing_maps}",
            )
        )
    except RuntimeError as error:
        checks.append(_check("carla_connection", False, str(error)))

    return {"ok": all(item["ok"] for item in checks), "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument(
        "--benchmark", type=Path, default=PACKAGE_ROOT / "configs" / "benchmark.json"
    )
    args = parser.parse_args()
    result = inspect_environment(args.host, args.port, args.timeout, args.benchmark)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
