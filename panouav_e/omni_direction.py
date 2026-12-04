"""Training-only panoramic target direction supervision."""
import numpy as np


SCHEMA = 'current_target_direction_sincos_v1'


def supervision_config():
    return dict(
        enabled=True,
        schema=SCHEMA,
        units='sin_cos_unitless',
        source='bbox_estimate.jsonl:target_azimuth_deg,target_elevation_deg',
        output=['sin_azimuth', 'cos_azimuth', 'sin_elevation', 'cos_elevation'],
        loss='smooth_l1',
        beta=1.0,
        loss_weight=0.1,
        visibility_mask='bbox_estimate.jsonl:erp_visible',
        invisible_direction_loss='zero',
        input='fused_observation_prefix',
        gradient_to_shared_encoder=True,
        feedback_to_action_head=False,
        inference_head=False,
    )


def validate_assets(root, config, manifest_hashes):
    """Validate the split contract; direction labels are read from each episode."""
    if config != supervision_config():
        raise ValueError('Omni direction supervision differs from the fixed experiment contract')
    # Keep this explicit so a future cached direction representation cannot be
    # silently reused with a different split.
    return dict(**config,
                train_manifest_sha256=manifest_hashes['train_manifest_sha256'],
                val_manifest_sha256=manifest_hashes['val_manifest_sha256'])


def prepare_direction_batch(samples):
    values = np.stack([s['omni_direction']['vector'] for s in samples]).astype(np.float32)
    mask = np.asarray([s['omni_direction']['mask'] for s in samples], dtype=bool)
    if values.shape != (len(samples), 4) or mask.shape != (len(samples),):
        raise ValueError('Omni direction supervision requires vectors [B,4] and mask [B]')
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite omni direction supervision')
    return dict(vector=values, mask=mask)


def auxiliary_loss_scales(samples, accumulation_steps=1):
    actions = sum(int(np.count_nonzero(s['action_mask'])) for s in samples)
    points = sum(int(np.count_nonzero(s['target_trajectory']['mask'])) for s in samples)
    visible = sum(int(s['omni_direction']['mask']) for s in samples)
    return np.asarray([
        accumulation_steps / max(actions, 1),
        accumulation_steps / max(3 * points, 1),
        accumulation_steps / max(4 * visible, 1),
    ], dtype=np.float32)


def _smooth_l1(error, beta):
    import jax.numpy as jnp
    absolute = jnp.abs(error)
    return jnp.where(absolute < beta, 0.5 * error**2 / beta, absolute - 0.5 * beta)


def target_and_direction_loss(model, rng, observation, actions, mask, targets, *,
                              weight_target=0.1, weight_direction=0.1, beta=1.0,
                              loss_scales=None):
    """One shared forward pass for velocity, future position and current bearing."""
    import jax.numpy as jnp
    per_step, prediction, direction = model.compute_loss_with_target_trajectory_and_direction(
        rng, observation, actions, train=False)
    if prediction.shape != targets['positions'].shape:
        raise ValueError('Target trajectory prediction/label shapes differ')
    if direction.shape != targets['direction']['vector'].shape:
        raise ValueError('Omni direction prediction/label shapes differ')
    if loss_scales is None:
        loss_scales = jnp.asarray([
            1 / jnp.maximum(mask.sum(), 1),
            1 / jnp.maximum(3 * targets['mask'].sum(), 1),
            1 / jnp.maximum(4 * targets['direction']['mask'].sum(), 1),
        ])
    action = jnp.where(mask, per_step, 0.).sum() * loss_scales[0]
    target_error = jnp.where(targets['mask'][..., None], prediction - targets['positions'], 0.)
    target_loss = _smooth_l1(target_error, beta).sum() * loss_scales[1]
    direction_error = jnp.where(targets['direction']['mask'][..., None],
                                direction - targets['direction']['vector'], 0.)
    direction_loss = _smooth_l1(direction_error, beta).sum() * loss_scales[2]
    total = action + weight_target * target_loss + weight_direction * direction_loss
    return total, dict(
        action_loss=action,
        target_trajectory_loss=target_loss,
        weighted_target_trajectory_loss=weight_target * target_loss,
        omni_direction_loss=direction_loss,
        weighted_omni_direction_loss=weight_direction * direction_loss,
    )


class OmniDirectionMetrics:
    def __init__(self):
        self.vector_error = 0.0
        self.azimuth_error = 0.0
        self.elevation_error = 0.0
        self.count = 0

    def update(self, prediction, target, mask):
        prediction, target, mask = map(np.asarray, (prediction, target, mask))
        if prediction.shape != (4,) or target.shape != (4,) or mask.shape != ():
            raise ValueError('Omni direction metrics require one vector and scalar mask')
        if not bool(mask):
            return
        if not np.isfinite(prediction).all() or not np.isfinite(target).all():
            raise ValueError('Nonfinite omni direction prediction or target')
        pred_az = np.arctan2(prediction[0], prediction[1])
        true_az = np.arctan2(target[0], target[1])
        pred_el = np.arctan2(prediction[2], prediction[3])
        true_el = np.arctan2(target[2], target[3])
        az_error = np.arctan2(np.sin(pred_az - true_az), np.cos(pred_az - true_az))
        self.vector_error += float(np.abs(prediction - target).mean())
        self.azimuth_error += float(np.abs(az_error))
        self.elevation_error += float(np.abs(pred_el - true_el))
        self.count += 1

    def result(self):
        if not self.count:
            return dict(omni_direction_vector_MAE=None, omni_direction_AE_deg=None,
                        omni_direction_elevation_AE_deg=None, omni_direction_valid_samples=0)
        return dict(
            omni_direction_vector_MAE=self.vector_error / self.count,
            omni_direction_AE_deg=np.degrees(self.azimuth_error / self.count),
            omni_direction_elevation_AE_deg=np.degrees(self.elevation_error / self.count),
            omni_direction_valid_samples=self.count,
        )
