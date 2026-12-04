# PanoUAV-E adaptation
"""Episode lists exported from the audited training manifests."""
from pathlib import Path, PurePosixPath
import json


def episode_name(record):
    """Logical path relative to train_data, including episodes stored in ZIPs."""
    if record.get("archive"):
        return record["member_prefix"]
    return str(PurePosixPath(record["path"]).relative_to("train_data"))


def read_manifest(path):
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not records:
        raise ValueError(f"Empty manifest: {path}")
    return records


def validate_splits(records):
    for split, entries in records.items():
        for field in ("episode_id", "content_sha256"):
            if len({r[field] for r in entries}) != len(entries):
                raise ValueError(f"Duplicate {field} within {split}")
        names = [episode_name(r) for r in entries]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate episode path within {split}")
        if any(r["split"] != split for r in entries):
            raise ValueError(f"Incorrect split label in {split}")
    for field in ("scene", "route_id", "episode_id", "content_sha256"):
        overlap = {r[field] for r in records["train"]} & {r[field] for r in records["val"]}
        if overlap:
            raise ValueError(f"Train/Val {field} overlap: {sorted(overlap)[:3]}")
    if {episode_name(r) for r in records["train"]} & {episode_name(r) for r in records["val"]}:
        raise ValueError("Train/Val episode path overlap")


def check_episode_list(path, records):
    actual = Path(path).read_text().splitlines()
    expected = [episode_name(r) for r in records]
    if actual != expected:
        raise ValueError(f"{path} differs from the training manifest; regenerate both lists with "
                         "tools/export_panouav_splits.py. Changing only TXT does not change training.")
