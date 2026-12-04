"""Causal observation preparation for an online, fixed-heading controller."""
from collections.abc import Mapping
import numpy as np
from PIL import Image
from panouav_e.history_length import ObservationHistoryBuffer
from panouav_e.visual_reference import reference_image_224


class EpisodeObservations:
    def __init__(self, first_erp_rgb, initial_box_xyxy, instruction):
        """The box is in original-image pixels and is used only at initialization."""
        image = self._rgb(first_erp_rgb)
        if isinstance(initial_box_xyxy, Mapping):
            box = dict(initial_box_xyxy)
        else:
            coordinates = np.asarray(initial_box_xyxy, dtype=float)
            if coordinates.shape != (4,):
                raise ValueError("initial_box_xyxy must contain x1, y1, x2, y2")
            box = dict(zip(("x1", "y1", "x2", "y2"), coordinates.tolist()))
        self.reference = np.asarray(reference_image_224(image, box), dtype=np.uint8)
        self.instruction = str(instruction)
        self.history = ObservationHistoryBuffer(3)

    @staticmethod
    def _rgb(value):
        array = np.asarray(value)
        if array.dtype != np.uint8 or array.ndim != 3 or array.shape[-1] != 3:
            raise ValueError("Provide uint8 RGB, not OpenCV BGR")
        if array.shape[1] != 2 * array.shape[0]:
            raise ValueError("A full spherical ERP must have a 2:1 width/height ratio")
        return Image.fromarray(array, "RGB")

    def observe(self, erp_rgb, timestamp_s, measured_velocity_xyz_mps):
        """Call at every 10 Hz capture, even while a previous inference is pending."""
        image = np.asarray(self._rgb(erp_rgb).resize((448, 224), Image.Resampling.BICUBIC))
        self.history.append(timestamp_s, image)
        sample = self.history.snapshot()
        sample.update(reference_image=self.reference.copy(), language=self.instruction,
                      state=np.asarray(measured_velocity_xyz_mps, dtype=np.float32))
        return sample


def first_control_velocity(actions, max_speed_mps=6.):
    """The benchmark controller caps speed after inference; raw outputs stay unchanged."""
    value = np.asarray(actions, dtype=np.float32)
    if value.shape != (10, 3) or not np.isfinite(value).all():
        raise ValueError("Expected finite [10,3] velocity chunk")
    command = value[0].copy()
    if max_speed_mps is not None:
        if not np.isfinite(max_speed_mps) or max_speed_mps <= 0:
            raise ValueError("max_speed_mps must be positive")
        command *= min(1., float(max_speed_mps) / max(float(np.linalg.norm(command)), 1e-12))
    return command
