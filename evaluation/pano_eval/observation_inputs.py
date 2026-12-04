"""Common first-frame target reference and fixed tracking text helpers."""
import math
import numpy as np
from PIL import Image
CONTEXT_SCALE=2.5
def letterbox(image, resolution):
    """Resolution is [width,height]; preserve the whole image, never target crop."""
    width, height = map(int, resolution)
    if min(width, height) <= 0:
        raise ValueError("Invalid resolution")
    scale = min(width/image.width, height/image.height)
    size = (max(1, round(image.width*scale)), max(1, round(image.height*scale)))
    resized = image.resize(size, Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    canvas.paste(resized, ((width-size[0])//2, (height-size[1])//2))
    return np.asarray(canvas)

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
    crop, _ = crop_erp_target(image, box, context_scale=context_scale)
    return letterbox(crop, (224, 224))

def _target_kind(route):
    kind = str(route.get("target_kind") or "").lower()
    blueprint = str(route.get("target_blueprint") or "").lower()
    if kind in {"human", "person", "pedestrian"} or "walker" in blueprint:
        return "human"
    if kind in {"uav", "drone"} or "uav" in blueprint or "drone" in blueprint:
        return "UAV"
    return "vehicle"

def build_tracking_instruction(route):
    """Describe target identity without embedding frame-specific coordinates."""
    kind = _target_kind(route)
    plural = {"vehicle": "vehicles", "human": "humans", "UAV": "UAVs"}[kind]
    return (
        f"Track the {kind} designated in the initial reference frame. "
        f"Maintain the identity of this same {kind} throughout the episode, "
        "regardless of its current position, viewing angle, or visibility. "
        f"Ignore other similar {plural}. "
        "Continue following the target with fixed UAV heading, and reacquire it "
        "after temporary occlusion or disappearance."
    )
