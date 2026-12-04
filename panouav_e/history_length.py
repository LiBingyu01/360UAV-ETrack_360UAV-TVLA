"""Fixed-length history contracts for the target-trajectory ablation."""
from pathlib import Path
from functools import lru_cache
import numpy as np

from .action_protocol import HISTORY_LENGTH_MODELS, TARGET_AUX_WEIGHT_MODELS

SOURCE_REPO = 'model/01_vla/pi05_history_target_aux_length_ablation'
LENGTHS = (1, 2, 3, 5, 9)


def temporal_contract(length):
    if type(length) is not int or length < 1:
        raise ValueError('History length must include at least the current frame')
    layout = {}
    for index, lag in enumerate(range(length-1, 0, -1)):
        layout[f'history_t_minus_{lag}'] = [128*index, 128*(index+1)]
    start = 128*(length-1)
    layout.update(current_t=[start,start+512], reference=[start+512,start+768])
    return dict(history_length=length, history_stride=1,
                frames=[f't-{lag}' for lag in range(length-1,0,-1)]+['t'],
                time_offsets_s=[-lag/10 for lag in range(length-1,-1,-1)],
                history_tokens=128, current_tokens=512, reference_tokens=256,
                prefix_layout=layout,
                invalid_history_attention='key_value_masked_stable_invalid_queries')


def validate_temporal_config(name, cfg):
    obs, temporal = cfg['observation'], cfg.get('temporal', {})
    expected_length = int(name.rsplit('_h',1)[1]) if name in HISTORY_LENGTH_MODELS else 3
    expected = temporal_contract(expected_length)
    if (obs.get('history_length') != expected_length or obs.get('history_stride') != 1
            or obs.get('history_sampling') is not None or not temporal.get('enabled')
            or temporal.get('history_token_compression', {}).get('output_tokens') != 128):
        raise ValueError('Temporal model length/stride/compression differs from its registered contract')
    if name in HISTORY_LENGTH_MODELS:
        if cfg['model']['repo'] != SOURCE_REPO:
            raise ValueError('Length ablations must share their isolated implementation')
        for key in ('history_frames','history_time_offsets_s'):
            target = expected['frames' if key=='history_frames' else 'time_offsets_s']
            if obs.get(key) != target:
                raise ValueError(f'History metadata differs: {key}')
        if (temporal.get('prefix_layout') != expected['prefix_layout']
                or temporal.get('current_tokens') != 512 or temporal.get('reference_tokens') != 256):
            raise ValueError('Temporal prefix layout differs from configured length')
    return expected


def model_source_root(root, name):
    if name in TARGET_AUX_WEIGHT_MODELS:
        return Path(root)/'model/01_vla/pi05_history_target_aux_lambda_ablation'
    if name in HISTORY_LENGTH_MODELS:
        return Path(root)/SOURCE_REPO
    from .action_protocol import ALIGNED_OPENPI_MODELS
    return Path(root)/'model/01_vla'/(name if name in ALIGNED_OPENPI_MODELS else 'openpi')


@lru_cache(maxsize=32)
def configured_length(root, name):
    if name not in HISTORY_LENGTH_MODELS:
        return 3
    import yaml
    cfg = yaml.safe_load((Path(root)/f'configs/panouav_e/{name}.yaml').read_text())
    return validate_temporal_config(name,cfg)['history_length']


def slot_values(length, width, *, source=False):
    """Match legacy float32 values exactly at every shared relative lag."""
    values = np.zeros((length+int(source),width),np.float32)
    # Python scalar arithmetic before float32 conversion avoids roundoff from
    # float32 arange arithmetic and matches the legacy literals at L=3.
    values[:length,0] = [(0.001-0.002*lag if source else 0.01*(1-lag))
                         for lag in range(length-1,-1,-1)]
    if source:
        values[-1,0] = .003
    return values


class ObservationHistoryBuffer:
    """Episode-local 10 Hz observations, independent of inference requests.

    Call append for every captured observation, including while a prediction
    is pending. snapshot returns owned arrays at the latest capture time.
    """
    def __init__(self, length):
        temporal_contract(length)
        self.length = length
        self.reset()

    def reset(self):
        self._images, self._times = [], []

    def append(self, timestamp, image):
        timestamp = float(timestamp)
        image = np.asarray(image)
        if not np.isfinite(timestamp) or image.shape != (224,448,3) or image.dtype != np.uint8:
            raise ValueError('Expected finite timestamp and uint8 ERP [224,448,3]')
        if self._times and not np.isclose(timestamp-self._times[-1],.1,atol=.002,rtol=0):
            raise ValueError('History buffer must receive every adjacent 10 Hz observation')
        self._times.append(timestamp); self._images.append(image.copy())
        self._times = self._times[-self.length:]; self._images = self._images[-self.length:]

    def snapshot(self):
        if not self._times:
            raise ValueError('No current observation in this episode')
        from .history import observation_history_metadata
        indices, valid, offsets = observation_history_metadata(
            len(self._times)-1,self._times,history_length=self.length)
        return dict(images=np.stack([self._images[i] for i in indices]),
                    history_valid_mask=valid,history_time_offsets=offsets)
