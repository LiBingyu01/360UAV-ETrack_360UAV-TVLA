"""OpenPI native action-expert LoRA with a frozen, mmap-cached SigLIP."""
import hashlib
from pathlib import Path
import numpy as np


def trainable_filter():
    from flax import nnx
    def selected(path, value):
        return path[0] != 'PaliGemma' or 'lora' in '/'.join(map(str,path))
    return nnx.All(nnx.Param, selected)


class VisionCache:
    def __init__(self, root, directory, name, graph, params, mesh, batch, *, feature_cache_disk=True):
        import jax
        from flax import nnx
        from openpi.training import sharding
        from panouav_e.peft_cache import TensorFeatureCache
        self.cache=TensorFeatureCache(directory,disk=feature_cache_disk)
        self.batch=batch
        base=Path(root)/f'checkpoints_pretrained/01_vla/{name}/base/params'
        identity=[(str(p.relative_to(base)),p.stat().st_size,p.stat().st_mtime_ns)
                  for p in sorted(base.rglob('*')) if p.is_file()]
        self.namespace=name+'-siglip-bf16-v1-'+hashlib.sha256(repr(identity).encode()).hexdigest()
        # The compiled function owns only frozen vision parameters, never mutable
        # donated training buffers or CPU optimizer/activation state.
        vision=nnx.merge(graph,params).PaliGemma.img
        vg,vp=nnx.split(vision)
        self.vision_params=jax.tree.map(lambda x:x.copy(),vp)
        self.shard=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec(sharding.DATA_AXIS))
        def encode(p, images):
            import jax.numpy as jnp
            return nnx.merge(vg,p)(images,train=False)[0].astype(jnp.bfloat16)
        self.encode=jax.jit(encode,in_shardings=(sharding.fsdp_sharding(vp,mesh),self.shard),out_shardings=self.shard)

    def get(self, samples, obs):
        import jax
        import torch
        import ml_dtypes
        from panouav_e.peft_cache import frame_key
        keys=[frame_key(s,-1,prefix=self.namespace) for s in samples]
        values=[self.cache.get(k) for k in keys]
        missing=[i for i,v in enumerate(values) if v is None]
        if missing:
            images=np.asarray(obs.images['base_0_rgb'])
            padded=np.stack([images[missing[i%len(missing)]] for i in range(self.batch)])
            encoded=np.asarray(jax.device_get(self.encode(self.vision_params,jax.device_put(padded,self.shard))))
            for j,i in enumerate(missing):
                value=torch.from_numpy(encoded[j].view(np.uint16).copy()).view(torch.bfloat16)
                self.cache.put(keys[i],{'tokens':value})
                values[i]={'tokens':value}
        arrays=[v['tokens'].view(torch.uint16).numpy().view(ml_dtypes.bfloat16) for v in values]
        return jax.device_put(np.stack(arrays),self.shard)


def cached_loss(model,rng,observation,actions,mask,vision_tokens):
    """Native flow objective; only the frozen image embedding is substituted."""
    import jax
    import jax.numpy as jnp
    from openpi.models.pi0 import make_attn_mask
    _,noise_rng,time_rng=jax.random.split(rng,3)
    noise=jax.random.normal(noise_rng,actions.shape)
    time=jax.random.beta(time_rng,1.5,1,actions.shape[:-2])*.999+.001
    x_t=time[...,None,None]*noise+(1-time[...,None,None])*actions
    tokens=[];masks=[]
    for name in observation.images:
        # Both absent wrist views are fully masked keys throughout the LLM.
        tokens.append(vision_tokens if name=='base_0_rgb' else jnp.zeros_like(vision_tokens))
        masks.append(jnp.repeat(observation.image_masks[name][:,None],vision_tokens.shape[1],axis=1))
    tokens.append(model.PaliGemma.llm(observation.tokenized_prompt,method='embed'))
    masks.append(observation.tokenized_prompt_mask)
    prefix=jnp.concatenate(tokens,axis=1);prefix_mask=jnp.concatenate(masks,axis=1)
    suffix,suffix_mask,suffix_ar,cond=model.embed_suffix(observation,x_t,time)
    input_mask=jnp.concatenate([prefix_mask,suffix_mask],axis=1)
    ar=jnp.concatenate([jnp.zeros(prefix.shape[1],dtype=bool),suffix_ar])
    (_,out),_=model.PaliGemma.llm([prefix,suffix],mask=make_attn_mask(input_mask,ar),
        positions=jnp.cumsum(input_mask,axis=1)-1,adarms_cond=[None,cond])
    v=model.action_out_proj(out[:,-model.action_horizon:])
    per_step=jnp.mean(jnp.square(v-(noise-actions)),axis=-1)
    return jnp.sum(per_step*mask)/jnp.maximum(mask.sum(),1)
