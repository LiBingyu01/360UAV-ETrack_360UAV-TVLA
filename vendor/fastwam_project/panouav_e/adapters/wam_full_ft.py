# PanoUAV-E adaptation
"""Native WAM joint/action-only training with an optional frozen-encoder PEFT mode."""
from contextlib import nullcontext
from types import MethodType
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.nn.attention import sdpa_kernel, SDPBackend
from .wam import fastwam_sample, openwam_sample


def _resolve_submodule(root, path):
    """Resolve dotted paths across native architectures and nn.Module trees."""
    current = root
    for part in path.split('.'):
        current = getattr(current, part, None)
        if current is None:
            raise AttributeError(f'{type(root).__name__} has no submodule path {path!r}')
    if not isinstance(current, nn.Module):
        raise TypeError(f'{path!r} resolved to {type(current).__name__}, not a module')
    return current


def _unwrap_method(module, name):
    method = getattr(module, name)
    if not hasattr(method, '__wrapped__'):
        raise RuntimeError(f'Expected audited no_grad decorator on {type(module).__name__}.{name}')
    setattr(module, name, MethodType(method.__wrapped__, module))


def _checkpoint_blocks(blocks):
    for block in blocks:
        original = block.forward
        def run(*args, _original=original, _block=block, **kwargs):
            if _block.training and torch.is_grad_enabled():
                return checkpoint(_original, *args, use_reentrant=False, **kwargs)
            return _original(*args, **kwargs)
        block.forward = run


def enable_full_finetuning(model, name):
    """Instance-only training policy; original repository defaults stay intact."""
    if getattr(model, '_panouav_full_ft', False):
        return
    if name == 'fastwam':
        vae, text = model.vae, model.text_encoder
        _unwrap_method(model, 'encode_prompt')
        def encode_video(this, video_tensor, tiled=False, **kwargs):
            if tiled:
                raise ValueError('Full-FT training uses the complete non-tiled ERP')
            return this.vae.model.encode(video_tensor.to(this.device), this.vae.scale)
        model._encode_video_latents = MethodType(encode_video, model)
        # The native fused BF16 masked SDPA backward produces NaNs for these
        # pretrained cross-attention values. The FP32-accumulating math backend
        # implements the identical attention equation, and is recompute-safe.
        original_layer = model.mot._forward_joint_layer
        def stable_layer(**kwargs):
            with sdpa_kernel(SDPBackend.MATH):
                return original_layer(**kwargs)
        def checkpoint_layer(**kwargs):
            if torch.is_grad_enabled():
                return checkpoint(stable_layer,use_reentrant=False,**kwargs)
            return original_layer(**kwargs)
        model.mot._forward_joint_layer = checkpoint_layer
    else:
        vae, text = model.video_backbone.vae, model.video_backbone.text_encoder
        # Load with full_finetune=True, before freeze_modules installs recursive wrappers.
        if any(getattr(m, '_openwam_no_grad_wrapped', False) for m in model.modules()):
            raise RuntimeError('Reload OpenWAM with full_finetune=True; frozen wrappers remain')
        _unwrap_method(model, 'prepare_inputs')
        _unwrap_method(model, 'preprocess')
        def batch_encode(this, videos, device):
            return this.model.encode(videos.to(device), this.scale)
        vae.batch_encode = MethodType(batch_encode, vae)
    # Non-reentrant checkpoints replay the same original computation. VAE methods
    # clear temporal caches per call; checkpoint the complete clip, not cache-mutating blocks.
    for method_name in ('encode', 'decode'):
        original = getattr(vae.model, method_name)
        def run(*args, _original=original, **kwargs):
            if torch.is_grad_enabled():
                return checkpoint(_original, *args, use_reentrant=False, **kwargs)
            return _original(*args, **kwargs)
        setattr(vae.model, method_name, run)
    _checkpoint_blocks(text.blocks)
    model.requires_grad_(True)
    model._panouav_full_ft = True


class FullFTWAM(nn.Module):
    def __init__(self, native, name, normalizer, *, reconstruction_weight=0.1,
                 activation_cpu_offload=False, training_objective='joint',
                 peft_cached=False,feature_cache_dir=None,last_layers=4,feature_cache_disk=True):
        super().__init__()
        if not getattr(native, '_panouav_full_ft', False):
            raise ValueError('Load with full_finetune=True')
        if training_objective not in ('joint', 'action_only'):
            raise ValueError('Unknown WAM training objective')
        if training_objective == 'action_only' and reconstruction_weight != 0:
            raise ValueError('Action-only training requires reconstruction_weight=0')
        if training_objective == 'joint' and reconstruction_weight <= 0:
            raise ValueError('A positive reconstruction weight is required for VAE decoder gradients')
        self.native = native
        self.name = name
        self.normalizer = normalizer
        self.reconstruction_weight = reconstruction_weight
        self.activation_cpu_offload = activation_cpu_offload
        self.training_objective = training_objective
        native.panouav_e_training_objective = training_objective
        self.disabled_modules = []
        self.peft_cached=peft_cached
        if peft_cached:
            if training_objective!='action_only' or activation_cpu_offload:
                raise ValueError('Cached PEFT requires action_only and no CPU offload')
            from panouav_e.peft_cache import configure_wam_peft
            self.feature_cache=configure_wam_peft(native,name,feature_cache_dir,last_layers,
                                                 feature_cache_disk=feature_cache_disk)
        if training_objective == 'action_only':
            # The final video layer contributes K/V to the action branch; its
            # output projection, cross-attention and MLP have no downstream use.
            vae_path = 'vae' if name == 'fastwam' else 'video_backbone.vae'
            dit_path = 'video_expert' if name == 'fastwam' else 'video_backbone.dit'
            vae = _resolve_submodule(native, vae_path)
            dit = _resolve_submodule(native, dit_path)
            last = len(dit.blocks) - 1
            self.disabled_modules = [f'{vae_path}.model.decoder', f'{vae_path}.model.conv2', f'{dit_path}.head']
            self.disabled_modules += [f'{dit_path}.blocks.{last}.{suffix}' for suffix in
                                      ('self_attn.q', 'self_attn.norm_q', 'self_attn.o',
                                       'cross_attn', 'norm3', 'ffn')]
            # Native Resample bypasses temporal downsampling on the first
            # frame. These convolutions are used only for subsequent frames.
            self.disabled_modules += [f'{vae_path}.model.encoder.{path}.time_conv'
                for path, module in vae.model.encoder.named_modules()
                if getattr(module, 'mode', None) == 'downsample3d' and hasattr(module, 'time_conv')]
            for path in self.disabled_modules:
                _resolve_submodule(native, path).requires_grad_(False)

    def forward(self, samples):
        context = torch.autograd.graph.save_on_cpu(pin_memory=True) if self.activation_cpu_offload else nullcontext()
        with context:
            return self._action_loss(samples) if self.training_objective == 'action_only' else self._loss(samples)

    def _action_loss(self, samples):
        """Native action flow matching, conditioned only on the current image.

        Retain gradients through VAE encoding, T5 and video context features.
        No future video, video noise/prediction/loss, or VAE decoding is needed.
        """
        if self.name == 'openwam_alpha':
            from .openwam_action_only import action_loss
            return action_loss(self.native, self.normalizer, samples)
        from .wam import pad_proprio, state_normalizer
        native = self.native
        device, dtype = native.device, native.torch_dtype
        pixels = torch.stack([torch.from_numpy(s['images'][-1].copy()).permute(2, 0, 1)
                              for s in samples]).unsqueeze(2).to(device=device, dtype=dtype) / 127.5 - 1
        latent = native._encode_video_latents(pixels)
        context, context_mask = native.encode_prompt([s['language'] for s in samples])
        state_norm = state_normalizer(self.normalizer)
        proprio = torch.stack([pad_proprio(torch.as_tensor(state_norm.normalize(s['state'])),
                                          native.proprio_dim) for s in samples]).to(device=device, dtype=dtype)
        context, context_mask = native._append_proprio_to_context(context, context_mask, proprio)
        actions = torch.stack([torch.as_tensor(self.normalizer.normalize(s['actions']))
                               for s in samples]).to(device=device, dtype=dtype)
        valid = torch.stack([torch.as_tensor(s['action_mask']) for s in samples]).to(device)
        if actions.shape[1:] != (25, 3) or not valid.any(dim=1).all():
            raise ValueError('Expected 25 XYZ actions and at least one valid target per sample')
        scheduler = native.train_action_scheduler
        timestep = scheduler.sample_training_t(batch_size=len(samples), device=device, dtype=dtype)
        noise = torch.randn_like(actions)
        noisy = scheduler.add_noise(actions, noise, timestep)
        target = scheduler.training_target(actions, noise, timestep)
        video = native.video_expert.prepare(x=latent, timestep=torch.zeros_like(timestep),
            context=context, context_mask=context_mask, action=None, fuse_vae_embedding_in_latents=True)
        action = native.action_expert.prepare(action_tokens=noisy, timestep=timestep,
                                             context=context, context_mask=context_mask)
        mask = native._build_mot_attention_mask(video_seq_len=video[0].shape[1],
            action_seq_len=action[0].shape[1], video_tokens_per_frame=video[-1], device=device)
        _, action_tokens = native.mot.forward_joint_core(video_tokens=video[0], action_tokens=action[0],
            video_freqs=video[5], action_freqs=action[5], video_t_mod=video[2], action_t_mod=action[2],
            video_context=video[3], video_context_mask=video[4],
            action_context=action[3], action_context_mask=action[4], attention_mask=mask)
        prediction = native.action_expert.post(action_tokens)
        per_action = (prediction.float() - target.float()).square().mean(dim=-1)
        per_sample = (per_action * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
        weight = scheduler.training_weight(timestep).to(per_sample)
        loss = native.loss_lambda_action * (per_sample * weight).mean()
        zero = loss.detach().new_zeros(())
        return dict(loss=loss, loss_native=loss.detach(), loss_action=loss.detach(),
                    loss_video=zero, loss_reconstruction=zero)

    def _loss(self, samples):
        native = self.native
        device = next(native.parameters()).device
        pixels = torch.stack([torch.from_numpy(s['future_video'].copy()).permute(3,0,1,2) for s in samples])
        pixels = pixels.to(device=device, dtype=torch.bfloat16) / 127.5 - 1
        valid = torch.stack([torch.as_tensor(s['future_video_mask']) for s in samples]).to(device)
        if self.name == 'fastwam':
            entries = [fastwam_sample(s, self.normalizer) for s in samples]
            batch = {k: torch.stack([s[k] for s in entries]) if torch.is_tensor(entries[0][k])
                     else [s[k] for s in entries] for k in entries[0]}
            # Reuse the native encoded latent for the reconstruction term, without
            # retaining a graph on the module after this forward call.
            original = native._encode_video_latents
            cache = []
            def capture(*args, **kwargs):
                z = original(*args, **kwargs); cache.append(z); return z
            native._encode_video_latents = capture
            try:
                loss, details = native.training_loss(batch)
            finally:
                native._encode_video_latents = original
            latent = cache[0]
            vae = native.vae
        else:
            batch = native.prepare_inputs([openwam_sample(s, self.normalizer) for s in samples])
            latent = batch['input_latents']
            details = native.compute_loss(**batch)
            loss = details['loss']
            vae = native.video_backbone.vae
        # Decode the original VAE latent, avoiding inference-only detach/clamp/PIL.
        reconstruction = vae.model.decode(latent, vae.scale)
        if reconstruction.shape != pixels.shape:
            raise ValueError(f'VAE reconstruction shape {reconstruction.shape} != {pixels.shape}')
        per_frame = (reconstruction.float() - pixels.float()).square().mean(dim=(1,3,4))
        reconstruction_loss = (per_frame * valid).sum() / valid.sum().clamp_min(1)
        return dict(loss=loss + self.reconstruction_weight * reconstruction_loss,
                    loss_native=loss.detach(), loss_reconstruction=reconstruction_loss.detach(),
                    loss_action=torch.as_tensor(details['loss_action'], device=device).detach(),
                    loss_video=torch.as_tensor(details['loss_video'], device=device).detach())


def gradient_audit(model):
    groups = {}
    missing, nonfinite, zero = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            if getattr(model, 'training_objective', 'joint') == 'action_only':
                continue
            raise RuntimeError(f'Frozen parameter: {name}')
        group = ('vae_decoder' if '.vae.model.decoder.' in name or '.vae.model.conv2.' in name else
                 'vae_encoder' if '.vae.' in name else 'text_encoder' if '.text_encoder.' in name else 'policy_world_model')
        stat = groups.setdefault(group, dict(parameters=0, tensors=0, tensors_with_gradient=0,
                                            tensors_with_nonzero_gradient=0))
        stat['parameters'] += param.numel(); stat['tensors'] += 1
        if param.grad is None:
            missing.append(name); continue
        stat['tensors_with_gradient'] += 1
        if not torch.isfinite(param.grad).all(): nonfinite.append(name)
        if torch.count_nonzero(param.grad): stat['tensors_with_nonzero_gradient'] += 1
        else: zero.append(name)
    return dict(groups=groups, missing=missing, nonfinite=nonfinite, zero_gradient_tensors=zero,
                passed=not missing and not nonfinite)


@torch.no_grad()
def predict_actions(native, name, normalizer, samples, *, steps=10):
    """Physical XYZ; only observation whitelist is consumed, never future video."""
    import numpy as np
    from PIL import Image
    from .wam import pad_proprio, state_normalizer
    from panouav_e.dataset import policy_observation
    predictions = []
    native.eval()
    device = next(native.parameters()).device
    for raw in samples:
        s = policy_observation(raw)
        state = pad_proprio(torch.from_numpy(state_normalizer(normalizer).normalize(s['state'])),
                            8 if name == 'fastwam' else 80).to(device)
        if name == 'fastwam':
            image = torch.from_numpy(s['images'][-1].copy()).permute(2,0,1).float()/127.5-1
            result = native.infer_action(prompt=s['language'],input_image=image,action_horizon=25,
                        proprio=state,num_inference_steps=steps,seed=42)
            pred = result['action']
        elif getattr(native, 'panouav_e_training_objective', 'joint') == 'action_only':
            from .openwam_action_only import infer_actions
            pred = infer_actions(native, normalizer, [s], steps=steps)[0]
        else:
            from openwam.deploy.denoise_schedule import make_schedule
            # Full FT updates T5: never reuse an embedding from an older weight.
            for module in native.modules():
                for attr in ('_prompt_embed_cache', 'prompt_embed_cache'):
                    cache = getattr(module, attr, None)
                    if isinstance(cache, dict): cache.clear()
            schedule = make_schedule('sync',video_scheduler=native.video_scheduler,
                        action_scheduler=native.action_scheduler,num_steps=steps,shift=5.)
            image = Image.fromarray(s['images'][-1])
            result = native.generate(schedule,s['language'],first_frame_image=image,num_frames=9,
                        action_num_frames=26,width=image.width,height=image.height,
                        num_inference_steps=steps,proprio=state.unsqueeze(0),decode_video=False,tiled=False,
                        seed=42)
            pred = result['actions']
            native.init_training_schedulers(1000)
        if torch.is_tensor(pred): pred = pred.detach().float().cpu().numpy()
        pred = np.asarray(pred).reshape(25,3)
        if not np.isfinite(pred).all(): raise FloatingPointError('Nonfinite WAM inference')
        predictions.append(normalizer.denormalize(pred))
    return np.stack(predictions)
