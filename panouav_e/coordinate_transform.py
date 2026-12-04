# PanoUAV-E adaptation
"""PanoUAV-E adaptation: CARLA world ↔ fixed initial-heading body velocities.

Radians; m/s; +x forward, +y right, +z up. This rotates velocity, not roll/pitch.
Source: carla_pano_etrack_dataset/coordinate_system.md and fixed_yaw_tracking_base.py.
"""
import numpy as np


def _rotate(velocity, yaw_rad):
    velocity = np.asarray(velocity)
    if velocity.shape[-1:] != (3,) or not np.isfinite(velocity).all():
        raise ValueError("Expected finite [..., 3] XYZ velocities in m/s")
    yaw = np.asarray(yaw_rad)
    if not np.isfinite(yaw).all():
        raise ValueError("Yaw must be finite radians")
    while yaw.ndim < velocity.ndim - 1:
        yaw = yaw[..., None]
    c, s = np.cos(yaw), np.sin(yaw)
    x, y, z = np.moveaxis(velocity, -1, 0)
    return np.stack(np.broadcast_arrays(c*x-s*y, s*x+c*y, z), axis=-1)


def world_to_body(velocity, initial_yaw_rad):
    return _rotate(velocity, -np.asarray(initial_yaw_rad))


def body_to_world(velocity, initial_yaw_rad):
    return _rotate(velocity, initial_yaw_rad)

