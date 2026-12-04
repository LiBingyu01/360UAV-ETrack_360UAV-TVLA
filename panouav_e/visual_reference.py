"""Persistent first-frame target appearance with horizontal ERP wraparound."""
from pathlib import Path
import hashlib
import io
import json
import math
import os
import shutil
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from .splits import episode_name
from .storage import EpisodeStore


REFERENCE_DIRECTORY = "target_first_frames_designated"
CONTEXT_SCALE = 2.5
REFERENCE_SCHEMA = "first_frame_erp_context_v1"
REFERENCE_FILES = ("target_crop.png", "target_context.png", "initial_erp_annotated.jpg", "reference.json")


def reference_directory(root, record):
    # ZIP episodes receive a small local sidecar directory, not an extracted dataset.
    return Path(root) / "train_data" / episode_name(record) / REFERENCE_DIRECTORY


def reference_contract():
    return dict(schema=REFERENCE_SCHEMA, frame=0, context_scale=CONTEXT_SCALE,
                persistent=True, image="target_context.png", resolution=[224, 224],
                image_slot="left_wrist_0_rgb", horizontal_wrap=True,
                resize="aspect_ratio_preserving_letterbox")


def model_reference_contract(name):
    """Keep reference-enabled checkpoints compatible; mark removal explicitly."""
    from .action_protocol import NO_REFERENCE_BASELINES
    if name in NO_REFERENCE_BASELINES:
        return dict(enabled=False, schema='no_visual_reference_v1', reference_tokens=0)
    return reference_contract()


def read_first_box(root, record):
    text = EpisodeStore(root, record).text("bbox_estimate.jsonl")
    for line in text.splitlines():
        if line.strip():
            box = json.loads(line)
            if int(box["frame"]) == 0:
                return box
    raise ValueError(f"No frame-0 target bbox: {episode_name(record)}")


def _target_extent(box, width, height):
    x1, y1, x2, y2 = (float(box[k]) for k in ("x1", "y1", "x2", "y2"))
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        raise ValueError("Target bbox coordinates must be finite")
    if not (0 <= x1 <= width and 0 <= x2 <= width and y1 < y2):
        raise ValueError("Invalid ERP target bbox")
    wraps = bool(box.get("wraps_seam", False)) or x2 < x1
    end = x2 + width if wraps else x2
    if not 0 < end - x1 <= width:
        raise ValueError("Target bbox must span between zero and one ERP circumference")
    top, bottom = max(0., y1), min(float(height), y2)
    if top >= bottom:
        raise ValueError("Target bbox lies outside the vertical image extent")
    return x1, top, end, bottom


def crop_erp_target(image, box, *, context_scale=CONTEXT_SCALE):
    """Crop original pixels with context; wrap horizontally and clip vertically."""
    if not math.isfinite(context_scale) or context_scale < 1:
        raise ValueError("Context scale must be finite and at least 1")
    image = image.convert("RGB")
    width, height = image.size
    x1, y1, x2, y2 = _target_extent(box, width, height)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left = math.floor(cx - min(width, (x2 - x1) * context_scale) / 2)
    right = math.ceil(cx + min(width, (x2 - x1) * context_scale) / 2)
    crop_width = min(width, right - left)
    requested_top = math.floor(cy - (y2 - y1) * context_scale / 2)
    requested_bottom = math.ceil(cy + (y2 - y1) * context_scale / 2)
    crop_height = min(height, requested_bottom - requested_top)
    top = max(0, min(requested_top, height - crop_height))
    bottom = top + crop_height
    start = left % width
    first_width = min(crop_width, width - start)
    segments = [[start, top, start + first_width, bottom]]
    if first_width < crop_width:
        segments.append([0, top, crop_width - first_width, bottom])
    result = Image.new("RGB", (crop_width, crop_height))
    offset = 0
    for segment in segments:
        piece = image.crop(segment)
        result.paste(piece, (offset, 0))
        offset += piece.width
    metadata = dict(context_scale=float(context_scale), image_size=[crop_width, crop_height],
                    source_segments_xyxy=segments, horizontal_wrap=len(segments) > 1,
                    vertical_boundary_adjusted=(top != requested_top or bottom != requested_bottom),
                    unwrapped_window_xyxy=[left, top, left + crop_width, bottom],
                    target_bbox_in_crop_xyxy=[x1-left, y1-top, x2-left, y2-top])
    return result, metadata


def reference_image_224(image, box, *, context_scale=CONTEXT_SCALE):
    """The same preprocessing for training assets and online initialization."""
    from .dataset import letterbox
    crop, _ = crop_erp_target(image, box, context_scale=context_scale)
    return letterbox(crop, (224, 224))


def _review_image(image, tight, context):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    for metadata, color in ((context, (0, 230, 255)), (tight, (255, 210, 0))):
        for x1, y1, x2, y2 in metadata["source_segments_xyxy"]:
            draw.rectangle([x1, y1, x2-1, y2-1], outline=color, width=3)
    draw.rectangle([8, 8, 480, 38], fill=(0, 0, 0))
    draw.text((16, 16), "YELLOW: first-frame target  |  CYAN: context crop", fill="white")
    return result


def generate_reference(root, record, *, context_scale=CONTEXT_SCALE):
    """Publish exactly four files after successful generation in a staging directory."""
    root = Path(root)
    store = EpisodeStore(root, record)
    box = read_first_box(root, record)
    image_name = "frames/frame_000000.jpg"
    image_bytes = store.read(image_name)
    source_hash = hashlib.sha256(image_bytes).hexdigest()
    with Image.open(io.BytesIO(image_bytes)) as source:
        original = source.convert("RGB")
    tight, tight_meta = crop_erp_target(original, box, context_scale=1.)
    context, context_meta = crop_erp_target(original, box, context_scale=context_scale)
    output = reference_directory(root, record)
    source = dict(image=image_name, bbox="bbox_estimate.jsonl", frame=0,
                  original_image_size=list(original.size), image_sha256=source_hash,
                  **{key: record[key] for key in ("path", "archive", "member_prefix") if key in record})
    metadata = dict(reference_frame_id=0,
                    reference_image=f"{REFERENCE_DIRECTORY}/target_context.png",
                    reference_bbox_xyxy=[float(box[k]) for k in ("x1", "y1", "x2", "y2")],
                    image_width=original.width, image_height=original.height,
                    crop_scale=float(context_scale), crop_size=224, coordinate_system="erp", reference_is_static=True,
                    schema=REFERENCE_SCHEMA, episode=episode_name(record),
                    episode_id=record.get("episode_id"), source=source, initial_bbox=box,
                    tight_crop=tight_meta, context_crop=context_meta,
                    resize="aspect_ratio_preserving_letterbox", annotation_source="bbox_estimate.jsonl:frame=0",
                    files=dict(target_crop="target_crop.png", target_context="target_context.png",
                               annotated="initial_erp_annotated.jpg"),
                    annotation_legend=dict(target="yellow", context="cyan"))
    if output.exists() and any(output.iterdir()):
        manifest = output / "reference.json"
        if not manifest.is_file():
            raise FileExistsError(f"Incomplete reference directory: {output}")
        previous = json.loads(manifest.read_text())
        if {k: v for k, v in previous.items() if k != "artifact_sha256"} != metadata:
            raise FileExistsError(f"Reference source or crop settings changed: {output}")
        for name, expected in previous["artifact_sha256"].items():
            if hashlib.sha256((output/name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Reference artifact checksum differs: {output/name}")
        return dict(episode=episode_name(record), output=str(output.relative_to(root)), status="verified_existing",
                    source_wrap=bool(box.get("wraps_seam")), context_wrap=context_meta["horizontal_wrap"])
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".reference-", dir=output.parent))
    try:
        from .dataset import letterbox
        Image.fromarray(letterbox(tight, (224, 224))).save(temporary/"target_crop.png")
        Image.fromarray(letterbox(context, (224, 224))).save(temporary/"target_context.png")
        _review_image(original, tight_meta, context_meta).save(temporary/"initial_erp_annotated.jpg", quality=95)
        metadata["artifact_sha256"] = {name: hashlib.sha256((temporary/name).read_bytes()).hexdigest()
                                       for name in REFERENCE_FILES if name != "reference.json"}
        (temporary/"reference.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False)+"\n")
        os.rename(temporary, output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return dict(episode=episode_name(record), output=str(output.relative_to(root)), status="created",
                source_wrap=bool(box.get("wraps_seam")), context_wrap=context_meta["horizontal_wrap"])


def load_reference_image(root, record):
    """Read the same saved context crop for every frame of an episode."""
    from .dataset import letterbox
    output = reference_directory(root, record)
    metadata = json.loads((output/"reference.json").read_text())
    if (metadata.get("schema") != REFERENCE_SCHEMA or metadata["reference_frame_id"] != 0
            or metadata["crop_scale"] != CONTEXT_SCALE or metadata["crop_size"] != 224
            or metadata["reference_is_static"] is not True or metadata["coordinate_system"] != "erp"
            or metadata["reference_image"] != f"{REFERENCE_DIRECTORY}/target_context.png"):
        raise ValueError(f"Visual reference contract differs: {output}")
    with Image.open(output.parent/metadata["reference_image"]) as image:
        result = letterbox(image.convert("RGB"), (224, 224))
    return result
