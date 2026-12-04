"""Differentiable native WAM samplers with a shared physical-action objective.

No expert actions, future pictures or current-frame target boxes enter sampling.
All ten denoising steps remain in the autograd graph.
"""
from contextlib import nullcontext
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.nn.attention import sdpa_kernel, SDPBackend

from panouav_e.dataset import policy_observation
from panouav_e.normalization import ActionNormalizer
from panouav_e.wam_protocol import masked_physical_error
from .wam import pad_proprio, state_normalizer


def recompute(fn, *args, **kwargs):
    return checkpoint(fn, *args, use_reentrant=False, **kwargs) if torch.is_grad_enabled() else fn(*args, **kwargs)


def stable_recompute(fn, *args, **kwargs):
    # The recomputed backward must use the same attention implementation.
    def run(*values,**options):
        with sdpa_kernel(SDPBackend.MATH):return fn(*values,**options)
    return recompute(run,*args,**kwargs)


def pixels(samples, key, device, dtype):
    arrays=[s['images'][-1] if key=='current' else s['reference_image'] for s in samples]
    return torch.stack([torch.from_numpy(np.array(v, copy=True)).permute(2, 0, 1) for v in arrays]).to(device=device, dtype=dtype)




def fast_video_cache(native, video, mask):
    """Native video prefill, checkpointed at layer boundaries for full FT."""
    mot=native.mot;expert=native.video_expert;x=video[0];keys=[];values=[]
    for index in range(mot.num_layers):
        def layer(value,layer_index=index):
            block=expert.blocks[layer_index]
            q,k,v,residual,gate,shift,scale,mlp_gate,_=mot._build_expert_attention_io(
                expert=expert,block=block,x=value,freqs=video[5],t_mod=video[2])
            mixed=mot._mixed_attention(q,k,v,mask)
            out=mot._apply_expert_post_block_tensor(block=block,residual_x=residual,
                mixed_attn_out=mixed,gate_msa=gate,shift_mlp=shift,scale_mlp=scale,gate_mlp=mlp_gate,
                context=video[3],context_mask=video[4])
            return out,k,v
        x,k,v=stable_recompute(layer,x);keys.append(k);values.append(v)
    return keys,values


def open_video_cache(native,inputs):
    """Native clean-frame video stream, retaining differentiable layer K/V."""
    import copy
    vb=native.video_backbone;driver=native.mot_driver
    latent=inputs['input_latents']
    state=vb.prepare(**dict(inputs,latents=latent,timestep=torch.zeros(latent.shape[0],device=latent.device,dtype=latent.dtype),
        force_per_token_t_mod=True,zero_clean_prefix_t_mod=True),use_gradient_checkpointing=False,use_gradient_checkpointing_offload=False)
    count=state.hidden_states.shape[1]
    mask=driver._build_attention_mask(count,10,driver._video_tokens_per_frame(state),device=latent.device)
    if mask[:count,count:].any():raise ValueError('Cannot cache a video stream that attends to denoising actions')
    keys=[];values=[];x=state.hidden_states
    for index in range(driver.num_layers):
        def layer(value,layer_index=index):
            fresh=copy.copy(state);fresh.hidden_states=value
            q,k,v,post=vb.pre_attn_at_layer(layer_index,fresh)
            mixed=driver._mixed_attention(q,k,v,mask[:count,:count])
            fresh=vb.post_attn_at_layer(layer_index,fresh,mixed.contiguous(),post)
            return fresh.hidden_states,k,v
        x,k,v=recompute(layer,x);keys.append(k);values.append(v)
    return keys,values,mask[count:,:]


def open_action_flow(native,inputs,actions,timestep,keys,values,mask):
    ab=native.action_backbone;driver=native.mot_driver
    cmask=inputs.get('context_mask')
    if cmask is None and inputs.get('seq_lens') is not None:
        cmask=torch.arange(inputs['context'].shape[1],device=actions.device)[None,:]<inputs['seq_lens'][:,None]
    state=ab.prepare_state(actions,timestep,context=inputs['context'],context_mask=cmask)
    for index in range(driver.num_layers):
        q,k,v,post=ab.pre_attn_at_layer(index,state)
        mixed=driver._mixed_attention(q,torch.cat([keys[index],k],dim=1),torch.cat([values[index],v],dim=1),mask)
        state=ab.post_attn_at_layer(index,state,mixed.contiguous(),post)
    return ab.extract_prediction(state)


class MatchedWAM(nn.Module):
    def __init__(self, native, name, normalizer):
        super().__init__()
        self.native, self.name, self.normalizer = native, name, normalizer

    def sample(self, samples, *, seed=None):
        samples=[policy_observation(s) for s in samples]
        if any('reference_image' not in s for s in samples):
            raise ValueError('Matched WAM requires the fixed first-frame target reference')
        param=next(self.parameters()); device=param.device
        generator=None if seed is None else torch.Generator(device=device).manual_seed(seed)
        noise=torch.randn((len(samples),10,3), generator=generator, device=device, dtype=torch.float32)
        # Identical FP32 integration/loss precision; native networks run in BF16.
        if self.name=='fastwam':
            normalized=self._fast(samples, noise)
        else:
            normalized=self._open(samples, noise)
        return normalized.float()*torch.as_tensor(self.normalizer.scale, device=device, dtype=torch.float32)+torch.as_tensor(self.normalizer.center, device=device, dtype=torch.float32)

    def forward(self, samples, loss_scale=1.):
        prediction=self.sample(samples)
        error, count=masked_physical_error(prediction, samples)
        return dict(loss=error*loss_scale, error_sum=error.detach(), valid_coordinates=count.detach())

    @torch.no_grad()
    def predict(self, samples, seed=17):
        return self.sample(samples, seed=seed).float().cpu().numpy()

    def _fast(self, samples, noise):
        n=self.native; device=n.device; dtype=n.torch_dtype
        current=n._encode_video_latents((pixels(samples,'current',device,dtype)/127.5-1).unsqueeze(2))
        reference=n._encode_video_latents((pixels(samples,'reference',device,dtype)/127.5-1).unsqueeze(2))
        # Encode independently: no RGB seam or resizing of either source image.
        latent=torch.cat([current,reference],dim=-1)
        context, cmask=n.encode_prompt([s['language'] for s in samples])
        sn=state_normalizer(self.normalizer)
        state=torch.stack([pad_proprio(torch.from_numpy(sn.normalize(s['state'])),n.proprio_dim) for s in samples]).to(device=device,dtype=dtype)
        context,cmask=n._append_proprio_to_context(context,cmask,state)
        video=n.video_expert.prepare(x=latent,timestep=torch.zeros(len(samples),device=device,dtype=dtype),
            context=context,context_mask=cmask,action=None,fuse_vae_embedding_in_latents=True)
        sv=video[0].shape[1]
        mask=n._build_mot_attention_mask(sv,10,video[-1],device)
        # Cache retains its graph: encoders and video expert receive action gradients.
        with sdpa_kernel(SDPBackend.MATH):
            keys,values=fast_video_cache(n,video,mask[:sv,:sv])
            times,deltas=n.infer_action_scheduler.build_inference_schedule(num_inference_steps=10,device=device,dtype=torch.float32)
            actions=noise
            for t,delta in zip(times,deltas):
                flow=stable_recompute(n._denoise_action_with_video_cache,latents_action=actions.to(dtype),
                    timestep_action=t.expand(len(samples)).to(dtype),context=context,context_mask=cmask,
                    video_cache_k=keys,video_cache_v=values,action_attention_mask=mask[sv:,:])
                actions=n.infer_action_scheduler.step(flow.float(),delta,actions)
        return actions

    def _open(self,samples,noise):
        from .openwam_action_only import observation_inputs
        from openwam.model.action_backbone.scheduler import ActionScheduler
        n=self.native
        inputs=observation_inputs(n,self.normalizer,samples)
        vae=n.video_backbone.vae
        ref=(pixels(samples,'reference',n.device,n.dtype)/127.5-1).unsqueeze(2)
        reference=vae.batch_encode(ref,n.device)
        inputs=dict(inputs,input_latents=torch.cat([inputs['input_latents'],reference],dim=-1))
        keys,values,mask=open_video_cache(n,inputs)
        scheduler=ActionScheduler()
        shift=n.action_backbone.shift_action
        scheduler.set_timesteps(10,shift=5. if shift is None else shift)
        actions=noise
        for i,t in enumerate(scheduler.timesteps):
            # Prepare fresh state on recompute; native per-layer checkpointing is safe.
            def flow_fn(x,time):
                return open_action_flow(n,inputs,x,time,keys,values,mask)
            flow=recompute(flow_fn,actions.to(n.dtype),t.to(device=n.device,dtype=n.dtype).expand(len(samples)))
            next_sigma=scheduler.sigmas[i+1] if i<9 else 0.
            actions=scheduler.flow_step(flow.float(),float(scheduler.sigmas[i]),float(next_sigma),actions)
        return actions




def load(root,name,*,device='cuda',statistics=None):
    from panouav_e.runtime import config_for
    from .common import parameter_report
    root=Path(root);cfg=config_for(name)
    normalizer=ActionNormalizer(statistics or root/'data/panouav_e/normalization.json','quantile')
    from .wam import load_fastwam,load_openwam
    from .wam_full_ft import FullFTWAM
    native,report=(load_fastwam if name=='fastwam' else load_openwam)(root,device=device,full_finetune=True)
    scope=FullFTWAM(native,name,normalizer,reconstruction_weight=0.,training_objective='action_only')
    report['disabled_modules']=scope.disabled_modules
    model=MatchedWAM(native,name,normalizer)
    report.update(parameter_report(model),objective='sampled_future10_physical_mae_v1',
                  full_finetune_scope='all active action-path parameters',peft=False,
                  frozen_parameter_names=[k for k,v in model.named_parameters() if not v.requires_grad])
    return model,report
