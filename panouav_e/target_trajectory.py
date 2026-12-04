"""Training-only target futures; policy observations never contain these labels."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np

SCHEMA = 'target_future10_current_tracker_origin_initial_heading_v1'


def supervision_config(*, loss_weight=0.1):
    if isinstance(loss_weight, bool) or not isinstance(loss_weight, (float, int)) or not math.isfinite(loss_weight) or loss_weight < 0:
        raise ValueError('Target auxiliary weight must be finite and nonnegative')
    return dict(enabled=True, schema=SCHEMA, horizon=10, interval_s=0.1,
                label_offset=1, units='m', coordinate_frame='initial_heading_body_xyz_up',
                origin='tracker_position_at_current_observation',
                source='trajectories_carla.csv:target_xyz_minus_current_tracker_xyz',
                loss='smooth_l1', beta=1.0, loss_weight=float(loss_weight),
                normalization='train_valid_future_points_per_axis_zscore',
                statistics='data/panouav_e/target_trajectory_v1/normalization.json',
                index='data/panouav_e/target_trajectory_v1/index.json',
                hidden_dim=256, input='fused_observation_prefix',
                gradient_to_shared_encoder=True, feedback_to_action_head=False,
                tail='mask', visibility_mask=False, inference_head=False)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def future_target_positions(tracker, target, frames, yaw, horizon=10):
    """All future points use the SAME present tracker origin and fixed yaw axes."""
    from .coordinate_transform import world_to_body
    tracker, target = np.asarray(tracker, np.float64), np.asarray(target, np.float64)
    frames = np.asarray(frames, np.int64)
    positions = frames[..., None] + 1 + np.arange(horizon)
    valid = positions < len(target)
    delta = target[np.minimum(positions, len(target)-1)] - tracker[frames][..., None, :]
    values = world_to_body(delta, yaw).astype(np.float32)
    return np.where(valid[..., None], values, 0.), valid


def validate_assets(root, config, manifest_hashes, *, loss_weight=0.1):
    root = Path(root)
    if config != supervision_config(loss_weight=loss_weight):
        raise ValueError('Target trajectory supervision differs from the fixed experiment contract')
    index = json.loads((root/config['index']).read_text())
    stats = json.loads((root/config['statistics']).read_text())
    if index.get('schema') != SCHEMA or stats.get('schema') != SCHEMA:
        raise ValueError('Wrong target trajectory schema')
    for split in ('train', 'val'):
        if index['manifest_sha256'][split] != manifest_hashes[split+'_manifest_sha256']:
            raise ValueError('Target trajectory cache does not match the current split')
    if (stats.get('split') != 'train' or stats.get('train_manifest_sha256') !=
            manifest_hashes['train_manifest_sha256'] or
            index.get('normalization_sha256') != sha256(root/config['statistics'])):
        raise ValueError('Target statistics must come exclusively from the matching Train split')
    normalizer = TargetNormalizer(stats)
    return dict(**config, index_sha256=sha256(root/config['index']),
                normalization_sha256=sha256(root/config['statistics']),
                mean_m=normalizer.mean.tolist(), std_m=normalizer.scale.tolist())


class TargetNormalizer:
    def __init__(self, statistics):
        stats = (json.loads(Path(statistics).read_text())
                 if isinstance(statistics, (str, Path)) else statistics)
        self.mean = np.asarray(stats['mean'], np.float32)
        self.scale = np.asarray(stats['std'], np.float32)
        if (self.mean.shape != (3,) or self.scale.shape != (3,) or
                not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all() or
                np.any(self.scale <= 0)):
            raise ValueError('Target normalization requires finite XYZ means and positive scales')

    def normalize(self, positions):
        return (positions-self.mean)/self.scale

    def denormalize(self, values):
        return values*self.scale+self.mean


def prepare_target_batch(samples, normalizer):
    values = np.stack([s['target_trajectory']['positions'] for s in samples])
    mask = np.stack([s['target_trajectory']['mask'] for s in samples])
    if values.shape != (len(samples), 10, 3) or mask.shape != (len(samples), 10) or mask.dtype != np.bool_:
        raise ValueError('Target supervision requires positions [B,10,3] and boolean mask [B,10]')
    if not np.isfinite(values[mask]).all():
        raise ValueError('Nonfinite valid target supervision')
    # Replace invalid entries before normalization, including NaN padding.
    values = np.where(mask[..., None], values, normalizer.mean)
    return dict(positions=normalizer.normalize(values).astype(np.float32), mask=mask)


def target_loss_scales(samples, accumulation_steps=1):
    actions = sum(int(np.count_nonzero(s['action_mask'])) for s in samples)
    points = sum(int(np.count_nonzero(s['target_trajectory']['mask'])) for s in samples)
    return np.asarray([accumulation_steps/max(actions, 1),
                       accumulation_steps/max(3*points, 1)], np.float32)


def trajectory_loss(model, rng, observation, actions, mask, targets, *, weight=0.1,
                    beta=1.0, loss_scales=None):
    import jax.numpy as jnp
    per_step, prediction = model.compute_loss_with_target_trajectory(rng, observation, actions, train=False)
    if prediction.shape != targets['positions'].shape or targets['mask'].shape != prediction.shape[:2]:
        raise ValueError('Target trajectory prediction/label shapes differ')
    if loss_scales is None:
        loss_scales = jnp.asarray([1/jnp.maximum(mask.sum(), 1),
                                  1/jnp.maximum(3*targets['mask'].sum(), 1)])
    action = jnp.where(mask, per_step, 0.).sum()*loss_scales[0]
    error = jnp.where(targets['mask'][..., None], prediction-targets['positions'], 0.)
    absolute = jnp.abs(error)
    smooth = jnp.where(absolute < beta, 0.5*error**2/beta, absolute-0.5*beta)
    auxiliary = smooth.sum()*loss_scales[1]
    return action+weight*auxiliary, dict(action_loss=action, target_trajectory_loss=auxiliary,
                                        weighted_target_trajectory_loss=weight*auxiliary)


class TargetTrajectoryMetrics:
    """ADE over all valid points; FDE at exactly 1 s, excluding truncated futures."""
    def __init__(self):
        self.distance_sum = self.final_sum = 0.0
        self.points = self.full_horizon_samples = 0

    def update(self, prediction, target, mask):
        prediction, target, mask = map(np.asarray, (prediction, target, mask))
        if prediction.shape != (10, 3) or target.shape != (10, 3) or mask.shape != (10,):
            raise ValueError('Target trajectory metrics require one ten-step XYZ trajectory')
        if not np.isfinite(prediction).all() or not np.isfinite(target[mask]).all():
            raise ValueError('Nonfinite target trajectory prediction or valid target')
        distances = np.linalg.norm(prediction[mask]-target[mask], axis=-1)
        self.distance_sum += float(distances.sum())
        self.points += int(mask.sum())
        if mask.all():
            self.final_sum += float(np.linalg.norm(prediction[-1]-target[-1]))
            self.full_horizon_samples += 1

    def result(self):
        return dict(target_ADE_m=self.distance_sum/self.points if self.points else None,
                    target_FDE_1s_m=self.final_sum/self.full_horizon_samples if self.full_horizon_samples else None,
                    target_valid_points=self.points, target_full_horizon_samples=self.full_horizon_samples)
