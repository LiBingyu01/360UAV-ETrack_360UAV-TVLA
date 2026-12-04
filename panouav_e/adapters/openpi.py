# PanoUAV-E adaptation
"""PanoUAV-E adaptation: native JAX PI0/PI05 core and masked generated-action objective."""
from pathlib import Path
import os
import sys
import json
import math
from functools import lru_cache
import numpy as np
from panouav_e.action_protocol import ALIGNED_OPENPI_MODELS, ALIGNED_PI05_MODELS, ERP_GRID_MODELS, SPHERE_POS_MODELS, BBOX_SUPERVISED_MODELS, TEMPORAL_OPENPI_MODELS, action_horizon, ours_action_loss_config
from panouav_e.action_protocol import TARGET_TRAJECTORY_MODELS, OMNI_DIRECTION_MODELS, HISTORY_LENGTH_MODELS
from panouav_e.action_protocol import NO_REFERENCE_BASELINES, ALIGNED_PI0_MODELS, TARGET_AUX_WEIGHT_MODELS
from panouav_e.history_length import model_source_root, configured_length, slot_values


def configure_imports(root,name=None):
    root=Path(root)
    # PanoUAV-E adaptation: allocate on demand on shared GPUs; the default JAX
    # reservation otherwise requests 75% of each card before any model runs.
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
    source_root=model_source_root(root,name)
    repository=source_root.name
    # A worker can evaluate more than one model in-process. Never let an
    # already-cached `openpi.*` package from the other isolated source tree win.
    previous=os.environ.get('PANO_OPENPI_REPOSITORY')
    if previous is not None and previous != repository:
        for module_name in list(sys.modules):
            if module_name == 'openpi' or module_name.startswith('openpi.'):
                del sys.modules[module_name]
    os.environ['PANO_OPENPI_REPOSITORY']=repository
    sys.path.insert(0,str(source_root/'src'))
    sys.path.insert(0,str(source_root/'packages/openpi-client/src'))
    os.environ['OPENPI_DATA_HOME']=str(root/'checkpoints_pretrained/01_vla/openpi/assets')
    # Use the isolated JAX environment's CUDA12.9 compiler instead of the host's
    # CUDA12.4 ptxas, which XLA flags for known clamping compilation defects.
    cuda=root/'.venvs/panouav-openpi/lib/python3.11/site-packages/nvidia/cuda_nvcc'
    if (cuda/'bin/ptxas').exists():
        compiler_bin=str(cuda/'bin')
        if os.environ.get('PATH','').split(':')[0]!=compiler_bin:
            os.environ['PATH']=compiler_bin+':'+os.environ.get('PATH','')
        flags=os.environ.get('XLA_FLAGS','')
        if '--xla_gpu_cuda_data_dir' not in flags:
            os.environ['XLA_FLAGS']=flags+' --xla_gpu_cuda_data_dir='+str(cuda)


def _is_spatial_model(name):
    return name in BBOX_SUPERVISED_MODELS


def _checkpoint_tree_hash(path):
    import hashlib
    digest=hashlib.sha256()
    for item in sorted(Path(path).rglob('*')):
        if item.is_file():
            digest.update(str(item.relative_to(path)).encode()+b'\0')
            with item.open('rb') as stream:
                for chunk in iter(lambda:stream.read(8*1024*1024),b''):
                    digest.update(chunk)
    return digest.hexdigest()


def _history_initialization(root,name='pi05_ours_history'):
    if name not in TEMPORAL_OPENPI_MODELS:
        raise ValueError('History initialization requires a registered temporal variant')
    metadata_name = 'pi05_history_target_aux' if name in TARGET_AUX_WEIGHT_MODELS else name
    metadata=json.loads((Path(root)/f'configs/panouav_e/{metadata_name}_initialization.json').read_text())
    checkpoint=Path(metadata['checkpoint'])
    if not checkpoint.is_absolute():checkpoint=Path(root)/checkpoint
    if _checkpoint_tree_hash(checkpoint)!=metadata['checkpoint_tree_sha256']:
        raise ValueError('History initialization checkpoint changed after the audited snapshot')
    normalization=Path(metadata['normalization'])
    if not normalization.is_absolute():normalization=Path(root)/normalization
    import hashlib
    if hashlib.sha256(normalization.read_bytes()).hexdigest()!=metadata['normalization_sha256']:
        raise ValueError('History initialization normalization changed')
    return checkpoint,metadata


def load(root,name,*,seed=42,peft_cached=False):
    initialization_name=NO_REFERENCE_BASELINES.get(name,name)
    if name not in ALIGNED_OPENPI_MODELS:
        raise ValueError(f'Choose an aligned OpenPI model: {ALIGNED_OPENPI_MODELS}')
    if name in ALIGNED_OPENPI_MODELS and peft_cached:
        raise ValueError(f'{name} matched protocol requires full fine-tuning')
    configure_imports(root,name)
    import jax
    import jax.numpy as jnp
    from flax import nnx,traverse_util
    from openpi.models.pi0_config import Pi0Config
    from openpi.models.model import restore_params
    import openpi.models.pi0_config as pi0_config_module
    expected_source=(model_source_root(root,name)/'src/openpi/models/pi0_config.py').resolve()
    actual_source=Path(pi0_config_module.__file__).resolve()
    if actual_source!=expected_source:
        raise RuntimeError(f'Wrong OpenPI source for {name}: {actual_source}; expected {expected_source}')
    print(f'OPENPI_IMPORT model={name} pi0_config={actual_source}',flush=True)
    config_kwargs=dict(action_dim=3,action_horizon=action_horizon(name),pi05=name in ALIGNED_PI05_MODELS,max_token_len=384,
                       action_expert_variant='gemma_300m_lora' if peft_cached else 'gemma_300m')
    if name in SPHERE_POS_MODELS:
        config_kwargs['sphere_position']=True
    if name in ALIGNED_OPENPI_MODELS:
        if name not in ALIGNED_PI0_MODELS:config_kwargs['spatial_grounding']=_is_spatial_model(name)
        config_kwargs['image_resolution']=(224,448)  # height, width
        from panouav_e.normalization import ActionNormalizer
        normalizer=ActionNormalizer(Path(root)/'data/panouav_e/normalization.json','quantile')
        config_kwargs.update(action_loss='sampled_action_mae',action_loss_scale=tuple(normalizer.scale),
                             denoising_steps=ours_action_loss_config()['denoising_steps'])
    if name in TEMPORAL_OPENPI_MODELS:
        config_kwargs.update(temporal_history=True,history_length=configured_length(root,name),history_token_count=128,
                             history_image_resolution=(224,448))
    if name in TARGET_TRAJECTORY_MODELS:
        config_kwargs.update(target_trajectory=True, target_trajectory_hidden_dim=256)
    if name in OMNI_DIRECTION_MODELS:
        config_kwargs.update(omni_direction=True, omni_direction_hidden_dim=256)
    config=Pi0Config(**config_kwargs)
    reference=nnx.eval_shape(config.create,jax.random.key(seed))
    ref=traverse_util.flatten_dict(nnx.state(reference).to_pure_dict())
    initialization_ref=ref
    if name not in ALIGNED_PI0_MODELS and initialization_name in ('pi05','pi05_ours_only_ERP','pi05_only_history',*TARGET_TRAJECTORY_MODELS,*SPHERE_POS_MODELS):
        # Reproduce the existing ours RNG stream, including head initialization,
        # before initializing the shared 3D action interface. Drop the auxiliary
        # parameters before loading: the baseline has no BBox head at runtime.
        from dataclasses import replace
        paired_kwargs=dict(spatial_grounding=True)
        if name in TARGET_TRAJECTORY_MODELS:paired_kwargs['target_trajectory']=False
        if name in OMNI_DIRECTION_MODELS:paired_kwargs['omni_direction']=False
        paired=nnx.eval_shape(replace(config,**paired_kwargs).create,jax.random.key(seed))
        initialization_ref=traverse_util.flatten_dict(nnx.state(paired).to_pure_dict())
        if name in TARGET_TRAJECTORY_MODELS:
            initialization_ref.update({k:v for k,v in ref.items() if k[0]=='target_trajectory_head'})
        if name in OMNI_DIRECTION_MODELS:
            initialization_ref.update({k:v for k,v in ref.items() if k[0]=='omni_direction_head'})
    history_from_base=False
    if name in TEMPORAL_OPENPI_MODELS:
        initialization_checkpoint,initialization_metadata=_history_initialization(root,name)
        history_from_base=initialization_metadata.get('checkpoint_format')=='openpi_pretrained_params'
        if history_from_base:
            loaded=traverse_util.flatten_dict(restore_params(initialization_checkpoint,restore_type=np.ndarray))
        else:
            import orbax.checkpoint as ocp
            with ocp.PyTreeCheckpointer() as checkpointer:
                metadata=checkpointer.metadata(str(initialization_checkpoint))
            metadata_flat=traverse_util.flatten_dict(metadata.tree)
            pure_reference=traverse_util.unflatten_dict({
                key: jax.ShapeDtypeStruct(value.shape, value.dtype) for key, value in metadata_flat.items()})
            restore_args=jax.tree.map(lambda _: ocp.ArrayRestoreArgs(restore_type=np.ndarray), pure_reference)
            with ocp.PyTreeCheckpointer() as checkpointer:
                restored=checkpointer.restore(str(initialization_checkpoint), args=ocp.args.PyTreeRestore(
                    item=pure_reference, restore_args=restore_args))
            loaded=traverse_util.flatten_dict(restored)
    else:
        checkpoint_name='pi05' if name in ALIGNED_PI05_MODELS else initialization_name
        loaded=traverse_util.flatten_dict(restore_params(Path(root)/f'checkpoints_pretrained/01_vla/{checkpoint_name}/base/params',restore_type=np.ndarray))
    extra=set(initialization_ref)-set(loaded)
    def allowed_extra(key):
        return (peft_cached and 'lora' in '/'.join(key)) or (
            (initialization_name in ('pi05','pi05_ours','pi05_ours_only_ERP','pi05_ours_only_Bbox',*SPHERE_POS_MODELS) or history_from_base) and key[0]=='spatial_grounding_head') or (
            name in SPHERE_POS_MODELS and key==('PaliGemma','img','sphere_pos_kernel')) or (
            name in TEMPORAL_OPENPI_MODELS and key[0].startswith('history_')) or (
            name in TARGET_TRAJECTORY_MODELS and key[0]=='target_trajectory_head') or (
            name in OMNI_DIRECTION_MODELS and key[0]=='omni_direction_head')
    if set(loaded)-set(ref) or any(not allowed_extra(k) for k in extra):
        raise ValueError(f'Backbone keys differ: missing={set(ref)-set(loaded)}, unexpected={set(loaded)-set(ref)}')
    original_total=sum(v.size for v in loaded.values())
    allowed={'action_in_proj','action_out_proj','state_proj'}
    changed=[];original_interface=0;new_interface=0
    rng=np.random.default_rng(seed)
    target_rng=np.random.default_rng(np.random.SeedSequence([seed,260411]))
    direction_rng=np.random.default_rng(np.random.SeedSequence([seed,260412]))
    for key in sorted(extra):
        shape=initialization_ref[key].shape
        if key[0]=='target_trajectory_head':
            # Independent generator: adding the head cannot perturb action/history initialization.
            if key[-1]=='query':value=target_rng.normal(0,.02,shape)
            elif key[-1]=='bias':value=np.zeros(shape)
            else:
                limit=math.sqrt(6/(shape[-2]+shape[-1]));value=target_rng.uniform(-limit,limit,shape)
            loaded[key]=value.astype(np.float32)
        elif key[0]=='omni_direction_head':
            # Independent generator: adding the direction head cannot perturb
            # the shared history/action initialization or target head.
            if key[-1]=='query':value=direction_rng.normal(0,.02,shape)
            elif key[-1]=='bias':value=np.zeros(shape)
            else:
                limit=math.sqrt(6/(shape[-2]+shape[-1]));value=direction_rng.uniform(-limit,limit,shape)
            loaded[key]=value.astype(np.float32)
        elif name in SPHERE_POS_MODELS and key==('PaliGemma','img','sphere_pos_kernel'):
            # Do not consume the matched interface RNG stream for this zero residual.
            if shape != (3,1152):raise ValueError('Unexpected sphere projection shape')
            loaded[key]=np.zeros(shape,dtype=np.float32)
        elif key[0]=='spatial_grounding_head':
            if key[-1]=='query':value=rng.normal(0,.02,shape)
            elif key[-1]=='bias':value=np.zeros(shape)
            else:
                limit=math.sqrt(6/(shape[-2]+shape[-1]));value=rng.uniform(-limit,limit,shape)
            if name in TEMPORAL_OPENPI_MODELS and not history_from_base:
                raise ValueError(f'History source checkpoint unexpectedly lacks grounding key {key}')
            loaded[key]=value.astype(np.float32)
        elif name in TEMPORAL_OPENPI_MODELS and key[0].startswith('history_'):
            if key[0]=='history_time_slots':
                loaded[key]=slot_values(shape[0],shape[1])
            elif key[0]=='history_source_embeddings':
                loaded[key]=slot_values(shape[0]-1,shape[1],source=True)
            elif key[-1]=='bias':
                loaded[key]=np.zeros(shape,dtype=np.float32)
            elif key[-1]=='kernel' and key[0]=='history_token_compressor':
                value=np.zeros(shape,dtype=np.float32)
                for out_row in range(8):
                    for out_col in range(16):
                        out_index=out_row*16+out_col
                        for in_row in range(2):
                            for in_col in range(2):
                                in_index=(2*out_row+in_row)*32+(2*out_col+in_col)
                                value[in_index,out_index]=.25
                loaded[key]=value
            elif key[-1]=='kernel' and key[0]=='history_time_projection':
                loaded[key]=np.zeros(shape,dtype=np.float32)
            else:
                raise ValueError(f'Unexpected history initialization key {key}')
        else:
            # Zero B preserves the pretrained function before the first update.
            loaded[key]=(np.zeros(shape,dtype=np.float32) if key[-1].endswith('_b') else
                         rng.normal(0,.01,shape).astype(np.float32))
    for key,spec in ref.items():
        if key[0] in allowed:
            original_interface+=loaded[key].size;new_interface+=math.prod(spec.shape)
        if loaded[key].shape!=spec.shape:
            if key[0] not in allowed:raise ValueError(f'Forbidden core shape change: {key}')
            if key[-1]=='bias':value=np.zeros(spec.shape,dtype=np.float32)
            else:value=(rng.standard_normal(spec.shape)/math.sqrt(spec.shape[0])).astype(np.float32)
            changed.append('/'.join(key));loaded[key]=value
    model=config.load(traverse_util.unflatten_dict({k:jnp.asarray(loaded[k],dtype=spec.dtype) for k,spec in ref.items()}))
    if hasattr(model,'spatial_grounding_head') != _is_spatial_model(name):
        raise RuntimeError('Spatial grounding head must exist only on spatial PanoUAV models')
    total=sum(math.prod(v.shape) for v in ref.values())
    head_parameters=sum(math.prod(value.shape) for key,value in ref.items() if key[0]=='spatial_grounding_head')
    report=dict(original_total_parameters=original_total,total_parameters=total,trainable_parameters=total,
                trainable_ratio=1.,original_interface_parameters=original_interface,new_interface_parameters=new_interface,
                delta_parameters=total-original_total,spatial_grounding_head_parameters=head_parameters,
                reinitialized=changed,core_weights='strict keys and shapes retained')
    if name in ALIGNED_PI0_MODELS:
        report.update(initialization_checkpoint=str(Path(root)/'checkpoints_pretrained/01_vla/pi0/base/params'),
                      initialization_source_model='pi0',initialization_seed=seed,
                      added_parameter_groups=[],state_conditioning='native continuous state projection')
    if initialization_name in ('pi05','pi05_ours_only_ERP',*SPHERE_POS_MODELS):
        report.update(initialization_checkpoint=str(Path(root)/'checkpoints_pretrained/01_vla/pi05/base/params'),
                      initialization_source_model='pi05',initialization_seed=seed,
                      shared_initialization='matches pi05_ours including action interface RNG; auxiliary head omitted')
    if name in SPHERE_POS_MODELS:
        from panouav_e.panorama_grounding import sphere_position_contract
        report.update(added_parameter_groups=['PaliGemma/img/sphere_pos_kernel'],
                      sphere_position_parameters=3456,sphere_position=sphere_position_contract())
    if name=='pi05_ours_only_Bbox':
        report.update(initialization_checkpoint=str(Path(root)/'checkpoints_pretrained/01_vla/pi05/base/params'),
                      initialization_source_model='pi05',initialization_seed=seed,
                      added_parameter_groups=['spatial_grounding_head'],
                      shared_initialization='identical to pi05_ours including BBox head and action interface')
    if name in TEMPORAL_OPENPI_MODELS:
        report.update(initialization_checkpoint=str(initialization_checkpoint),
                      initialization_step=initialization_metadata['checkpoint_step'],
                      initialization_source_model=initialization_metadata['source_model'],
                      initialization_format=initialization_metadata.get('checkpoint_format','panouav_pure_params'),
                      initialization_checkpoint_tree_sha256=initialization_metadata['checkpoint_tree_sha256'],
                      added_parameter_groups=['history_token_compressor','history_time_slots',
                                              'history_time_projection','history_source_embeddings'],
                      optimizer_state='new optimizer; source single-frame optimizer state is not restored')
    if name=='pi05_only_history':
        report.update(initialization_seed=seed,
                      shared_initialization='matches pi05_ours_history including action interface RNG; auxiliary head omitted')
    if name in TARGET_TRAJECTORY_MODELS:
        report.update(initialization_seed=seed,
            shared_initialization=('native pi0 common weights and action/state interface match pi0 seed 42; target head uses independent RNG'
                if name == 'pi0_history_target_aux' else
                'byte-identical to pi05_only_history; target head uses independent RNG'),
            target_trajectory_head_parameters=sum(math.prod(v.shape) for k,v in ref.items()
                                                   if k[0]=='target_trajectory_head'))
        report['added_parameter_groups'].append('target_trajectory_head')
    if name in HISTORY_LENGTH_MODELS:
        report.update(history_length=config.history_length,
            shared_initialization='common leaves byte-identical to target-aux baseline; relative-lag slots matched; independent target RNG')
    if name in OMNI_DIRECTION_MODELS:
        report.update(omni_direction_head_parameters=sum(math.prod(v.shape) for k,v in ref.items()
                                                          if k[0]=='omni_direction_head'))
        report['added_parameter_groups'].append('omni_direction_head')
    if peft_cached:
        from .openpi_peft import trainable_filter
        count=sum(v.size for v in jax.tree.leaves(nnx.state(model,trainable_filter())))
        report.update(trainable_parameters=count,trainable_ratio=count/total,
                      mode='frozen_siglip_paligemma_action_expert_lora',lora_rank=32,lora_layers=18,
                      trainable_parts='action expert LoRA plus action/state/time interface',
                      frozen_parts='all SigLIP, PaliGemma language weights and action expert base weights')
    if name in NO_REFERENCE_BASELINES:
        report.update(reference_conditioned=False,reference_tokens=0,current_image_tokens=512,
                      matched_reference_baseline=initialization_name)
    return model,config,report


@lru_cache(maxsize=1)
def _tokenizer():
    from openpi.models.tokenizer import PaligemmaTokenizer
    return PaligemmaTokenizer(max_len=384)


def apply_model_visual_prior(name,images):
    """Apply the proposed fixed ERP coordinate overlay only to spatial models."""
    if name not in ALIGNED_OPENPI_MODELS:
        raise ValueError('Unknown OpenPI model')
    if name not in ERP_GRID_MODELS:
        return images
    from panouav_e.panorama_grounding import apply_direction_grid
    return apply_direction_grid(images)


def prepare_batch(root,name,samples,*,statistics=None):
    configure_imports(root,name)
    import jax.numpy as jnp
    from openpi.models.model import Observation
    from openpi.models.tokenizer import PaligemmaTokenizer
    from panouav_e.normalization import ActionNormalizer
    path=Path(root)/'data/panouav_e/normalization.json'
    stats=statistics if statistics is not None else json.loads(path.read_text())
    mode='quantile' if name in ALIGNED_OPENPI_MODELS else 'zscore'
    normalizer=ActionNormalizer(stats,mode)
    state_norm=ActionNormalizer(dict(stats,actions=stats['state']),mode)
    tokenizer=_tokenizer()
    states=np.stack([state_norm.normalize(s['state']) for s in samples])
    tokens=[tokenizer.tokenize(s['language'],states[i] if name in ALIGNED_PI05_MODELS else None) for i,s in enumerate(samples)]
    image=np.stack([s['images'][-1] for s in samples])
    image=apply_model_visual_prior(name,image)
    image=image.astype(np.float32)/127.5-1
    expected=(224,448,3) if name in ALIGNED_OPENPI_MODELS else (224,224,3)
    if image.shape[1:]!=expected:raise ValueError(f'{name} requires current image shape {expected}')
    images={k:image if k=='base_0_rgb' else np.zeros((len(samples),224,224,3),np.float32)
            for k in ['base_0_rgb','left_wrist_0_rgb','right_wrist_0_rgb']}
    active={'base_0_rgb'}
    if name in NO_REFERENCE_BASELINES:
        # Do not encode a blank reference or pass masked reference tokens.
        # Extra sample reference/GT metadata is deliberately ignored.
        images={'base_0_rgb':image}
    elif name in ALIGNED_OPENPI_MODELS:
        if any('reference_image' not in sample for sample in samples):
            raise ValueError(f'{name} requires a persistent first-frame reference_image')
        reference=np.stack([sample['reference_image'] for sample in samples])
        if reference.shape!=(len(samples),224,224,3) or reference.dtype!=np.uint8:
            raise ValueError('Reference images must be uint8 [B,224,224,3]')
        # This slot carries a fixed target crop, without the ERP coordinate overlay.
        images['left_wrist_0_rgb']=reference.astype(np.float32)/127.5-1
        active.add('left_wrist_0_rgb')
    observation_kwargs=dict(images={k:jnp.asarray(v) for k,v in images.items()},
                    image_masks={k:jnp.full((len(samples),),k in active) for k in images},
                    state=jnp.asarray(states),tokenized_prompt=jnp.asarray(np.stack([t[0] for t in tokens])),
                    tokenized_prompt_mask=jnp.asarray(np.stack([t[1] for t in tokens])))
    if name in TEMPORAL_OPENPI_MODELS:
        if any('history_valid_mask' not in sample or 'history_time_offsets' not in sample for sample in samples):
            raise ValueError(f'{name} requires causal history_valid_mask and history_time_offsets')
        history=np.stack([s['images'] for s in samples])
        valid=np.stack([s['history_valid_mask'] for s in samples]).astype(np.bool_)
        offsets=np.stack([s['history_time_offsets'] for s in samples]).astype(np.float32)
        length=configured_length(root,name)
        if history.shape[1:]!=(length,224,448,3) or history.dtype!=np.uint8:
            raise ValueError(f'History images must be uint8 [B,{length},224,448,3]')
        if valid.shape!=(len(samples),length) or offsets.shape!=(len(samples),length):
            raise ValueError(f'History metadata must have shapes [B,{length}]')
        if not np.isfinite(offsets).all():
            raise ValueError('History time offsets must be finite')
        if (not valid[:,-1].all() or not np.allclose(offsets[:,-1],0,atol=1e-6)
                or np.any(offsets[valid]>1e-6)):
            raise ValueError('History must be causal and end at a valid current frame')
        history=apply_model_visual_prior(name,history.reshape(-1,224,448,3)).reshape(history.shape)
        observation_kwargs.update(history_images=jnp.asarray(history.astype(np.float32)/127.5-1),
                                  history_valid_mask=jnp.asarray(valid),
                                  history_time_offsets=jnp.asarray(offsets))
    obs=Observation(**observation_kwargs)
    horizon=action_horizon(name)
    actions=jnp.asarray(np.stack([normalizer.normalize(s['actions']) if 'actions' in s else np.zeros((horizon,3),np.float32) for s in samples]))
    mask=jnp.asarray(np.stack([s.get('action_mask',np.zeros(horizon,bool)) for s in samples]))
    if actions.shape!=(len(samples),horizon,3) or mask.shape!=(len(samples),horizon):
        raise ValueError(f'{name} requires action labels [B,{horizon},3] and mask [B,{horizon}]')
    return obs,actions,mask,normalizer


def masked_loss(model,rng,observation,actions,mask,loss_scales=None):
    import jax.numpy as jnp
    # PanoUAV-E adaptation: the native train flag enables a 95% random crop and
    # rotation. Disable those geometric augmentations to retain the entire ERP.
    # This flag does not freeze parameters or disable gradients/model.train().
    per_step=model.compute_loss(rng,observation,actions,train=False)
    scale=1./jnp.maximum(mask.sum(),1) if loss_scales is None else loss_scales[0]
    return jnp.sum(jnp.where(mask,per_step,0.))*scale


def prepare_grounding_batch(model_name,samples):
    if not _is_spatial_model(model_name):
        raise ValueError('Grounding supervision is exclusive to pi05_ours spatial models (including pi05_ours_history)')
    import jax.numpy as jnp
    if any('grounding' not in sample for sample in samples):
        raise ValueError(f'{model_name} requires include_grounding_targets=True')
    bbox=np.stack([s['grounding']['bbox'] for s in samples])
    if bbox.shape!=(len(samples),4) or not np.isfinite(bbox).all():
        raise ValueError('Grounding requires finite normalized ERP bbox corners [B,4]')
    bbox_mask=np.asarray([s['grounding'].get('bbox_mask') for s in samples])
    if bbox_mask.shape!=(len(samples),) or bbox_mask.dtype!=np.bool_:
        raise ValueError('Grounding requires a boolean bbox_mask for every sample')
    return {'bbox':jnp.asarray(bbox),'bbox_mask':jnp.asarray(bbox_mask)}


def panorama_grounding_loss(model_name,model,rng,observation,actions,mask,targets,weight=.25,
                            loss_scales=None,return_components=False):
    if not _is_spatial_model(model_name):
        raise ValueError('Grounding loss is exclusive to pi05_ours spatial models (including pi05_ours_history)')
    import jax.numpy as jnp
    per_step,prediction=model.compute_loss_with_grounding(rng,observation,actions,train=False)
    if targets['bbox_mask'].shape!=(per_step.shape[0],):
        raise ValueError('BBox visibility mask must have shape [B]')
    if loss_scales is None:
        loss_scales=jnp.array([1./jnp.maximum(mask.sum(),1),
                              1./jnp.maximum(4*targets['bbox_mask'].sum(),1)])
    # Explicit scales allow accumulation to equal a mean over the entire
    # optimizer batch, including its partially filled final batch.
    action=jnp.sum(jnp.where(mask,per_step,0.))*loss_scales[0]
    if prediction.shape!=targets['bbox'].shape or prediction.shape[-1]!=4:
        raise ValueError('BBox head and supervision must both have shape [B,4]')
    error=prediction-targets['bbox']
    # ERP horizontal coordinates are periodic: 0.99 and 0.01 are 0.02 apart.
    horizontal=(error[:,(0,2)]+.5)%1.-.5
    error=error.at[:,(0,2)].set(horizontal)
    error=jnp.where(targets['bbox_mask'][:,None],error,0.)
    bbox=jnp.square(error).sum()*loss_scales[1]
    weighted_bbox=weight*bbox
    loss=action+weighted_bbox
    if return_components:
        return loss,{'action_loss':action,'bbox_loss':weighted_bbox}
    return loss
