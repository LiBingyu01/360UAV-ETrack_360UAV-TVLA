"""Exact one-pass sampling with loss-free padding for static distributed shapes."""
import numpy as np


def epoch_update_indices(order, position, global_batch):
    """Return one optimizer batch, its real-slot mask and the next cursor.

    Padding reuses a finite sample's inputs but MUST have both losses masked.
    It never advances the cursor, wraps the permutation, or starts another epoch.
    """
    if global_batch < 1 or not 0 <= position < len(order):
        raise ValueError('Invalid single-epoch batch size or exhausted cursor')
    end = min(position + global_batch, len(order))
    real = np.asarray(order[position:end], dtype=np.int64)
    padded = np.full(global_batch, real[-1], dtype=np.int64)
    padded[:len(real)] = real
    return padded, np.arange(global_batch) < len(real), end


def validate_epoch_resume(order, sample_count, position, completed_steps, global_batch):
    """A resume must retain the exact full permutation at an optimizer boundary."""
    if (len(order) != sample_count or
            not np.array_equal(np.sort(order), np.arange(sample_count))):
        raise ValueError('Single-epoch resume requires a permutation of every training sample')
    if position != min(completed_steps * global_batch, sample_count):
        raise ValueError('Single-epoch resume cursor differs from completed optimizer updates')


def masked_padding_sample(sample):
    """Shallow-copy immutable inputs; replace only training masks, never originals."""
    padding=dict(sample, action_mask=np.zeros_like(sample['action_mask'], dtype=bool))
    if 'grounding' in sample:
        padding['grounding']=dict(sample['grounding'], bbox_mask=False)
    if 'target_trajectory' in sample:
        padding['target_trajectory']=dict(sample['target_trajectory'],
            mask=np.zeros_like(sample['target_trajectory']['mask'], dtype=bool))
    if 'omni_direction' in sample:
        padding['omni_direction']=dict(sample['omni_direction'], mask=False)
    return padding


def grounding_loss_scales(samples, accumulation_steps=1):
    """Scale each microbatch's sums so MultiSteps' mean is the full-batch mean.

    Action denominators count valid future commands. BBox denominators count
    visible current frames times four coordinates. These are separate masks.
    """
    actions = sum(int(np.count_nonzero(s['action_mask'])) for s in samples)
    visible = sum(int(s.get('grounding',{}).get('bbox_mask',False)) for s in samples)
    return np.asarray([accumulation_steps / max(actions, 1),
                       accumulation_steps / max(4 * visible, 1)], dtype=np.float32)
