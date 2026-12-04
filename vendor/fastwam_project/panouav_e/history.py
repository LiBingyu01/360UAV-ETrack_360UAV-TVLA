"""Causal frame selection before image decoding and visual encoding."""
import numpy as np


def validate_history_sampling(sampling):
    if sampling is None:
        return None
    if set(sampling) != {'strategy', 'max_frames', 'recent_frames'}:
        raise ValueError('History sampling requires strategy, max_frames and recent_frames')
    maximum, recent = sampling['max_frames'], sampling['recent_frames']
    if (sampling['strategy'] != 'recent_uniform' or type(maximum) is not int
            or type(recent) is not int or not 1 <= recent <= maximum):
        raise ValueError('Use recent_uniform with 1 <= recent_frames <= max_frames')
    return dict(sampling)


def sample_history_indices(length, sampling=None):
    """Indices into chronological history; keep current frame last, without padding."""
    if length < 1:
        raise ValueError('History must contain the current observation')
    sampling = validate_history_sampling(sampling)
    if sampling is None or length <= sampling['max_frames']:
        return list(range(length))
    recent = sampling['recent_frames']
    older_slots = sampling['max_frames'] - recent
    older = np.linspace(0, length - recent - 1, older_slots, dtype=int).tolist()
    return older + list(range(length - recent, length))


def history_config(observation):
    """Canonical configuration shared by training, inference and saved artifacts."""
    length, stride = observation['history_length'], observation['history_stride']
    sampling = validate_history_sampling(observation.get('history_sampling'))
    if (type(stride) is not int or stride < 1
            or (length is not None and (type(length) is not int or length < 1))):
        raise ValueError('Invalid history length or stride')
    if sampling is not None and length is not None:
        raise ValueError('Temporal sampling requires history_length=None; max_frames sets the cap')
    return dict(history_length=length, history_stride=stride, history_sampling=sampling)


def observation_history_indices(frame, *, history_length=1, history_stride=1,
                                history_sampling=None, pad=True):
    """Select from past/current frames only, at the existing observation stride."""
    cfg = history_config(dict(history_length=history_length, history_stride=history_stride,
                              history_sampling=history_sampling))
    if frame < 0:
        raise ValueError('Negative observation frame')
    indices = list(range(frame, -1, -cfg['history_stride']))
    if history_length is not None:
        indices = indices[:history_length]
    indices.reverse()
    indices = [indices[i] for i in sample_history_indices(len(indices), cfg['history_sampling'])]
    if pad and history_length is not None:
        indices = [indices[0]] * (history_length - len(indices)) + indices
    return indices


def observation_history_metadata(frame, times, *, history_length=1, history_stride=1,
                                  history_sampling=None):
    """Return causal indices, validity and real offsets in chronological order."""
    times = np.asarray(times, dtype=np.float64)
    if times.ndim != 1 or len(times) == 0 or not np.isfinite(times).all():
        raise ValueError('History timestamps must be a finite one-dimensional array')
    if not 0 <= frame < len(times):
        raise ValueError('History frame must lie inside the timestamp array')
    cfg = history_config(dict(history_length=history_length, history_stride=history_stride,
                              history_sampling=history_sampling))
    if cfg['history_length'] is None:
        raise ValueError('Fixed-length history metadata requires history_length')
    raw = list(range(frame, -1, -cfg['history_stride']))[:cfg['history_length']]
    raw.reverse()
    if cfg['history_length'] == 3 and cfg['history_stride'] == 1 and len(raw) > 1:
        # The temporal model is defined on adjacent 10 Hz observations. Keep
        # the real offsets below, but reject sparse sample indices instead of
        # silently presenting them as t-0.1/t-0.2.
        if not np.allclose(np.diff(times[np.asarray(raw)]), 0.1, atol=2e-3, rtol=0):
            raise ValueError('Three-frame history requires adjacent 10 Hz observation timestamps')
    missing = cfg['history_length'] - len(raw)
    indices = [raw[0]] * missing + raw
    valid = np.asarray([False] * missing + [True] * len(raw), dtype=bool)
    offsets = np.zeros(cfg['history_length'], dtype=np.float32)
    offsets[valid] = (times[np.asarray(raw)] - times[frame]).astype(np.float32)
    if indices[-1] != frame or not valid[-1] or abs(float(offsets[-1])) > 1e-6:
        raise AssertionError('History metadata must end at the current frame')
    return indices, valid, offsets


def selected_history_config(name, observation, selection):
    if name == 'uninavid':
        # Legacy checkpoints were trained with the complete 1 Hz history.
        # Reproduce that policy rather than silently changing it with today's YAML.
        return history_config(selection.get('history_config',
            dict(history_length=None, history_stride=10, history_sampling=None)))
    return history_config(observation)
