"""Panorama-specific visual prior and grounding target conventions."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json

import numpy as np
from PIL import Image


DIRECTION_CLASSES = ("front", "right", "rear", "left", "up", "down")
MASK_PATH = Path(__file__).resolve().parents[1] / "assets/panouav_e/erp_red_face_labels_448x224.png"


def normalized_erp_bbox(box):
    """Normalize original ERP corners; x1 > x2 represents a seam-crossing box."""
    corners = np.array([box[key] for key in ("x1", "y1", "x2", "y2")], dtype=np.float32)
    if not np.isfinite(corners).all():
        raise ValueError("ERP bbox coordinates must be finite")
    return corners / np.array([1920.0, 960.0, 1920.0, 960.0], dtype=np.float32)


def direction_class(azimuth_deg, elevation_deg):
    """Return the dominant cube-face direction for an ERP bearing."""
    azimuth = np.deg2rad(float(azimuth_deg))
    elevation = np.deg2rad(float(elevation_deg))
    horizontal = np.cos(elevation)
    x = horizontal * np.cos(azimuth)
    y = horizontal * np.sin(azimuth)
    z = np.sin(elevation)
    return int(np.argmax((x, y, -x, -y, z, -z)))


@lru_cache(maxsize=1)
def coordinate_grid_contract():
    """Version and checksum the static asset shared by training and inference."""
    metadata=json.loads(MASK_PATH.with_suffix('.json').read_text())
    if hashlib.sha256(MASK_PATH.read_bytes()).hexdigest()!=metadata['source_sha256']:
        raise ValueError('ERP coordinate overlay checksum differs from its metadata')
    return metadata


def panorama_input_contract():
    contract = baseline_panorama_input_contract()
    contract.update(schema='erp_448x224_reference_224_red_face_labels_v3',
                    coordinate_grid=coordinate_grid_contract())
    return contract


def baseline_panorama_input_contract():
    """Input contract for clean ERP baselines without the proposed grid cue."""
    return dict(schema='erp_448x224_reference_no_grid_v1', resolution=[448, 224],
                resize='aspect_ratio_preserving_no_padding', image_slot='base_0_rgb',
                position_embedding='bicubic_from_shared_16x16', patch_size=14)


def sphere_position_contract():
    return dict(schema='erp_patch_unit_ray_linear_residual_v1', enabled=True,
                image_slot='base_0_rgb', grid_shape=[16, 32], coordinate_frame='forward_right_up',
                coordinate_mapping='azimuth=2*pi*(col+0.5)/32-pi; elevation=pi/2-pi*(row+0.5)/16',
                ray='[cos(elevation)*cos(azimuth), cos(elevation)*sin(azimuth), sin(elevation)]',
                projection='linear_no_bias_3_to_1152', initialization='zeros',
                injection='after_patch_embedding_before_siglip_transformer',
                pretrained_position_embedding='retained_bicubic_from_shared_16x16',
                reference_sphere_position=False, target_conditioned=False,
                auxiliary_supervision=False)


def sphere_panorama_input_contract():
    contract = baseline_panorama_input_contract()
    contract.update(schema='erp_448x224_reference_sphere_pos_v1',
                    sphere_position=sphere_position_contract())
    return contract


def model_panorama_input_contract(name):
    from .action_protocol import ERP_GRID_MODELS, SPHERE_POS_MODELS, NO_REFERENCE_BASELINES
    if name in NO_REFERENCE_BASELINES:
        contract = baseline_panorama_input_contract()
        contract['schema'] = 'erp_448x224_no_reference_no_grid_v1'
        return contract
    if name in SPHERE_POS_MODELS:
        return sphere_panorama_input_contract()
    return panorama_input_contract() if name in ERP_GRID_MODELS else baseline_panorama_input_contract()


@lru_cache(maxsize=2)
def _model_input_overlay(width=224, height=112):
    if not MASK_PATH.is_file():
        raise FileNotFoundError(f"Missing fixed ERP coordinate overlay: {MASK_PATH}")
    metadata=coordinate_grid_contract()
    if (width,height)==(448,224):
        path=MASK_PATH
    elif (width,height)==(224,112):
        path=MASK_PATH.parents[2]/metadata['legacy_source']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=metadata['legacy_source_sha256']:
            raise ValueError('Legacy native-text overlay checksum differs')
    else:
        raise ValueError('Direction labels require an asset rasterized at the final input resolution')
    with Image.open(path) as source:
        overlay = source.convert("RGBA")
        if overlay.size!=(width,height):
            raise ValueError('Do not resize labels; render them at final input resolution')
    values=np.asarray(overlay).copy()
    values.setflags(write=False)
    return values


def apply_direction_grid(images):
    """After ERP resize, composite native-size text/lines before normalization.

    No target metadata is accepted and neither input nor text is resized here.
    """
    array = np.asarray(images)
    single = array.ndim == 3
    if single:
        array = array[None]
    if array.ndim != 4 or array.shape[1:] not in ((224, 448, 3), (224, 224, 3)):
        raise ValueError("Direction grid requires [B,224,448,3] ERP or legacy [B,224,224,3]")
    if array.dtype != np.uint8:
        raise ValueError("Direction grid must be applied before image normalization")
    result = array.copy()
    rectangular = array.shape[2] == 448
    start, end = (0, 224) if rectangular else (56, 168)
    overlay = _model_input_overlay(array.shape[2], end-start)
    alpha = overlay[..., 3:4].astype(np.float32) / 255.0
    content = result[:, start:end].astype(np.float32)
    result[:, start:end] = np.rint(
        content * (1.0 - alpha[None]) + overlay[None, ..., :3] * alpha[None]
    ).astype(np.uint8)
    return result[0] if single else result
