"""OpenWAM action flow conditioned on the current image, text and measured state.

Keep the original encoders, MoT blocks, action head and action scheduler. Future
video latents, video prediction and VAE decoding are absent in train and deploy.
"""
import torch
from PIL import Image

from panouav_e.dataset import policy_observation
from .wam import pad_proprio, state_normalizer


def observation_inputs(native, normalizer, samples):
    observations = [policy_observation(s) for s in samples]
    inputs = native.preprocess(
        frames=[[Image.fromarray(s['images'][-1])] for s in observations],
        text=[s['language'] for s in observations])
    if inputs['input_latents'].shape[2] != 1:
        raise ValueError('Action-only OpenWAM must encode one current image')
    state_norm = state_normalizer(normalizer)
    state = torch.stack([pad_proprio(torch.as_tensor(state_norm.normalize(s['state'])),
                                    native.proprio_dim) for s in observations])
    state = state.to(device=native.device, dtype=native.dtype)
    return native._append_proprio_context_token(inputs, state)


def predict_flow(native, inputs, noisy_actions, timestep, *, checkpointing):
    vb, ab = native.video_backbone, native.action_backbone
    clean = inputs['input_latents']
    pipeline = dict(inputs, latents=clean, timestep=torch.zeros_like(timestep),
                    force_per_token_t_mod=True, zero_clean_prefix_t_mod=True)
    context_mask = inputs.get('context_mask')
    if context_mask is None and inputs.get('seq_lens') is not None:
        positions = torch.arange(inputs['context'].shape[1], device=clean.device)
        context_mask = positions.unsqueeze(0) < inputs['seq_lens'].unsqueeze(1)
    vstate = vb.prepare(**pipeline, use_gradient_checkpointing=checkpointing,
                        use_gradient_checkpointing_offload=False)
    astate = ab.prepare_state(noisy_actions, timestep, context=inputs['context'],
                             context_mask=context_mask,
                             use_gradient_checkpointing=checkpointing,
                             use_gradient_checkpointing_offload=False)
    _, astate = native.mot_driver.run_joint_loop(
        vstate, astate, use_gradient_checkpointing=checkpointing,
        use_gradient_checkpointing_offload=False)
    # vb.finalize would predict video noise. Only extract the action stream.
    return ab.extract_prediction(astate)


def action_loss(native, normalizer, samples):
    inputs = observation_inputs(native, normalizer, samples)
    actions = torch.stack([torch.as_tensor(normalizer.normalize(s['actions'])) for s in samples])
    actions = actions.to(device=native.device, dtype=native.dtype)
    valid = torch.stack([torch.as_tensor(s['action_mask']) for s in samples]).to(native.device)
    if actions.shape[1:] != (25, 3) or valid.shape != actions.shape[:2] or not valid.any(dim=1).all():
        raise ValueError('Expected 25 XYZ actions and at least one valid action per sample')
    actions = torch.where(valid.unsqueeze(-1), actions, torch.zeros_like(actions))
    scheduler = native.action_scheduler
    ids = torch.randint(0, len(scheduler.timesteps), (len(samples),))
    timestep = scheduler.timesteps[ids].to(device=native.device, dtype=native.dtype)
    sigma = scheduler.sigmas[ids].to(device=native.device, dtype=native.dtype).view(-1, 1, 1)
    noise = torch.randn_like(actions)
    noisy = scheduler.add_noise(actions, noise, sigma)
    target = scheduler.training_target(actions, noise)
    prediction = predict_flow(native, inputs, noisy, timestep, checkpointing=True)
    loss = native._compute_action_loss(prediction, target, ids, scheduler,
                                       {'action_is_pad': ~valid}, native.device)
    zero = loss.detach().new_zeros(())
    return dict(loss=loss, loss_native=loss.detach(), loss_action=loss.detach(),
                loss_video=zero, loss_reconstruction=zero)


@torch.no_grad()
def infer_actions(native, normalizer, samples, *, steps=10, seed=42):
    from openwam.model.action_backbone.scheduler import ActionScheduler
    inputs = observation_inputs(native, normalizer, samples)
    scheduler = ActionScheduler()
    shift = native.action_backbone.shift_action
    scheduler.set_timesteps(steps, shift=5. if shift is None else shift)
    generator = torch.Generator(device=native.device).manual_seed(seed)
    actions = torch.randn((len(samples), 25, 3), generator=generator,
                          device=native.device, dtype=native.dtype)
    for i, timestep in enumerate(scheduler.timesteps):
        timestep = timestep.to(device=native.device, dtype=native.dtype).expand(len(samples))
        flow = predict_flow(native, inputs, actions, timestep, checkpointing=False)
        sigma_next = scheduler.sigmas[i+1] if i+1 < steps else 0.
        actions = scheduler.flow_step(flow, float(scheduler.sigmas[i]), float(sigma_next), actions)
    return actions
