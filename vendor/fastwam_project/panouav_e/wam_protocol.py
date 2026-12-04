"""Shared WAM experiment, matched to the clean pi05 action/data budget."""
import math

MODELS = ('fastwam', 'openwam_alpha')


def input_contract():
    return dict(schema='wam_clean_erp_reference_v1', resolution=[448, 224],
                reference_resolution=[224, 224], history_length=1,
                resize='aspect_ratio_preserving_no_padding', coordinate_grid=False,
                sphere_position=False, future_images_enter_policy=False,
                reference_source='first_frame_erp_context_v1')


def learning_rate(step, total=21091, peak=2.5e-5):
    """Same zero-based warmup/cosine schedule as the aligned OpenPI trainer."""
    warmup=max(1, min(1000, total//30))
    initial=peak/(warmup+1)
    if step < warmup:
        return initial+(peak-initial)*step/warmup
    progress=min(1., (step-warmup)/max(1, total-warmup))
    return peak*.1 + peak*.9*.5*(1+math.cos(math.pi*progress))


def masked_physical_error(prediction, samples):
    """Unreduced XYZ error; reduction across ranks/microbatches happens once."""
    import torch
    target=torch.stack([torch.as_tensor(s['actions']) for s in samples]).to(prediction.device)
    valid=torch.stack([torch.as_tensor(s['action_mask']) for s in samples]).to(prediction.device)
    if prediction.shape != target.shape or prediction.shape[1:] != (10, 3):
        raise ValueError('Matched WAM requires ten future physical XYZ commands')
    error=torch.where(valid[..., None], (prediction.float()-target.float()).abs(), 0.)
    return error.sum(), valid.sum()*3
