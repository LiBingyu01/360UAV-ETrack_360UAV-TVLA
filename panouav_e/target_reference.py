"""Tracking instructions and separate first-frame target metadata."""


IMAGE_WIDTH = 1920
IMAGE_HEIGHT = 960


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


def target_reference_metadata(first_box):
    """First-frame initialization geometry, kept separate from tracking text."""
    return {
        "language": "en",
        "image_path": "frames/frame_000000.jpg",
        "frame": 0,
        "erp_bbox": {
            "x1": float(first_box["x1"]),
            "y1": float(first_box["y1"]),
            "x2": float(first_box["x2"]),
            "y2": float(first_box["y2"]),
            "wraps_seam": bool(first_box["wraps_seam"]),
            "image_size": [IMAGE_WIDTH, IMAGE_HEIGHT],
        },
    }
