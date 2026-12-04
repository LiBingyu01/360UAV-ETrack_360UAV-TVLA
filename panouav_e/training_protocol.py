# PanoUAV-E adaptation
"""Shared data/validation contracts; each model retains its native trainer."""
from pathlib import Path
import hashlib
import json
import math
from .runtime import ROOT, config_for
from .splits import read_manifest, validate_splits, check_episode_list
from .history import history_config
from .action_protocol import ALIGNED_OPENPI_MODELS, ALIGNED_TRAINING_MODELS, ERP_GRID_MODELS, SPHERE_POS_MODELS, BBOX_SUPERVISED_MODELS, TEMPORAL_OPENPI_MODELS, action_horizon, ours_action_loss_config, ours_action_supervision_contract
from .action_protocol import TARGET_TRAJECTORY_MODELS, OMNI_DIRECTION_MODELS
from .action_protocol import NO_REFERENCE_BASELINES, TARGET_AUX_WEIGHT_VALUES

OPENPI_MODELS = ALIGNED_OPENPI_MODELS
# Keep the historical queue's public model list stable; the temporal model is
# independently registered below and is never silently added to that queue.
MODELS = ('pi0','pi05','pi05_ours','omtrackvla','uninavid','fastwam','openwam_alpha')
REGISTERED_MODELS = (*MODELS, *NO_REFERENCE_BASELINES, 'pi05_ours_history', 'pi05_only_history', 'pi05_ours_only_ERP', 'pi05_ours_only_Bbox', 'pi05_ours_only_bbox_history', *SPHERE_POS_MODELS, *TARGET_TRAJECTORY_MODELS)


def validate_training_data(name):
    cfg=config_for(name)
    grounding_enabled=bool(cfg.get('grounding',{}).get('enabled',False))
    if grounding_enabled != (name in BBOX_SUPERVISED_MODELS):
        raise ValueError('BBox supervision must match the registered model variant')
    if bool(cfg.get('target_trajectory',{}).get('enabled')) != (name in TARGET_TRAJECTORY_MODELS):
        raise ValueError('Target trajectory supervision must match the registered variant')
    if bool(cfg.get('omni_direction',{}).get('enabled')) != (name in OMNI_DIRECTION_MODELS):
        raise ValueError('Omni direction supervision must match the registered variant')
    a=cfg['action']
    expected=dict(dim=3,horizon=action_horizon(name),representation='xyz_velocity',units='m/s',
                  coordinate_frame='initial_heading_body_xyz_up',action_label_offset=1,tail='mask')
    for key,value in expected.items():
        if a.get(key)!=value:raise ValueError(f'{name}: invalid action contract {key}')
    if not cfg['training']['full_finetune']:raise ValueError('Full fine-tuning is required')
    splits={k:read_manifest(ROOT/cfg['dataset'][k]) for k in ('train','val')}
    validate_splits(splits)
    hashes={}
    for key,records in splits.items():
        check_episode_list(ROOT/cfg['dataset'][key+'_episode_list'],records)
        n=sum(r['num_samples'] for r in records)
        if n!=cfg['dataset'][key+'_samples']:raise ValueError(f'{key} sample count changed')
        hashes[key+'_manifest_sha256']=hashlib.sha256((ROOT/cfg['dataset'][key]).read_bytes()).hexdigest()
    norm=ROOT/a['normalization']['statistics']
    stats=json.loads(norm.read_text())
    if (stats.get('train_manifest_sha256')!=hashes['train_manifest_sha256'] or
        stats.get('count')!=cfg['dataset']['train_samples'] or stats.get('split')!='train' or
        stats.get('units')!='m/s' or stats.get('coordinate_frame')!=a['coordinate_frame']):
        raise ValueError('Normalization must match this Train split, XYZ units and frame')
    result=dict(model=name,**hashes,normalization_sha256=hashlib.sha256(norm.read_bytes()).hexdigest(),
                N_train_samples=cfg['dataset']['train_samples'],N_val_samples=cfg['dataset']['val_samples'],
                normalization_mode=a['normalization']['mode'],action_shape=[a['horizon'],3],
                checkpoint_selection='best_validation_MAE_XYZ_mps',tail='mask')
    if name=='uninavid':result['history_config']=history_config(cfg['observation'])
    if name=='omtrackvla':
        from .omtrack_protocol import action_contract
        if a.get('loss')!=action_contract() or a['normalization']['mode']!='quantile' or a['normalization'].get('clip'):
            raise ValueError('OmTrackVLA requires future-10 physical MAE and unclipped Train quantile normalization')
        if cfg['observation']['resolution']!=[384,384] or cfg['observation']['history_length']!=32:
            raise ValueError('OmTrackVLA must retain its native square visual preprocessing and 32-frame context')
        if cfg.get('visual_reference',{}).get('enabled') or cfg.get('grounding',{}).get('panorama_grid'):
            raise ValueError('OmTrackVLA uses native appearance instructions without visual-reference branches or ERP grids')
        result.update(action_supervision=action_contract(),
            target_reference=dict(schema='omtrackvla_first_frame_appearance_v1',input='native_instruction_text',
                                  source_frames=[0],persistent_per_episode=True),
            grounding_supervision=dict(enabled=False,loss_weight=0.0))
    from .wam_protocol import MODELS as WAM_MODELS, input_contract
    if name in WAM_MODELS:
        from .visual_reference import reference_contract
        if a.get('loss')!=ours_action_loss_config() or a['normalization']['mode']!='quantile' or a['normalization'].get('clip'):
            raise ValueError('Matched WAM requires unclipped quantile normalization and future-10 physical MAE')
        if cfg.get('wam_input')!=input_contract() or cfg.get('visual_reference')!=dict(enabled=True,**reference_contract()):
            raise ValueError('Matched WAM requires clean ERP and a persistent first-frame visual reference')
        if cfg['observation']['history_length']!=1 or cfg['observation']['resolution']!=[448,224]:
            raise ValueError('Matched WAM input must be single-frame 448x224 ERP')
        if cfg.get('grounding')!=dict(enabled=False,loss_weight=0.0):
            raise ValueError('Matched WAM has no BBox or grid supervision')
        result.update(action_supervision=ours_action_supervision_contract(),
            visual_reference=reference_contract(),image_preprocessing=input_contract(),
            grounding_supervision=dict(enabled=False,loss_weight=0.0))
    if name in ALIGNED_OPENPI_MODELS:
        if a.get('loss')!=ours_action_loss_config():
            raise ValueError(f'{name} requires future-10-step physical action MAE')
        result['action_supervision']=ours_action_supervision_contract()
        from .visual_reference import model_reference_contract
        from .panorama_grounding import model_panorama_input_contract, sphere_position_contract
        expected_reference=model_reference_contract(name)
        expected_config=expected_reference if name in NO_REFERENCE_BASELINES else dict(enabled=True,**expected_reference)
        if cfg.get('visual_reference')!=expected_config:
            raise ValueError(f'{name} visual reference config differs from the data loader')
        result['visual_reference']=expected_reference
        current=model_panorama_input_contract(name)
        if (cfg['observation']['resolution']!=current['resolution'] or
            cfg['observation']['resize']!=current['resize']):
            raise ValueError(f'{name} requires full ERP at 448x224 without padding')
        result['image_preprocessing']=current
        if name in ('pi05_ours_only_ERP','pi05_ours_only_Bbox',*SPHERE_POS_MODELS) and (
                cfg['observation'].get('history_length')!=1 or cfg['observation'].get('history_stride')!=1):
            raise ValueError('Single-component ablations require the current frame only')
        if name in SPHERE_POS_MODELS:
            if cfg.get('sphere_position')!=sphere_position_contract():
                raise ValueError('Spherical position config differs from the model geometry contract')
            if cfg['observation'].get('history_sampling') is not None or cfg.get('temporal',{}).get('enabled'):
                raise ValueError('Sphere-position-only does not use temporal history')
        if name in ERP_GRID_MODELS:
            if cfg['grounding'].get('panorama_grid')!=current['coordinate_grid']:
                raise ValueError(f'{name} coordinate grid config differs from the fixed input asset')
        else:
            if cfg['grounding'].get('panorama_grid') is not None:
                raise ValueError(f'{name} is a clean baseline and must not configure an ERP coordinate grid')
            if name not in TEMPORAL_OPENPI_MODELS and cfg['observation'].get('history_length')!=1:
                raise ValueError(f'{name} baseline requires the current frame only')
        supervision=dict(visibility_mask='bbox_estimate.jsonl:erp_visible',invisible_bbox_loss='zero',
                         bbox_reduction='mean_over_visible_samples_and_four_coordinates',
                         action_loss_on_invisible_frames=True)
        if grounding_enabled:
            if any(cfg['grounding'].get(key)!=value for key,value in supervision.items()):
                raise ValueError('pi05_ours requires visibility-masked bbox supervision')
            result['grounding_supervision']=dict(schema='visible_bbox_v1',**supervision,
                loss_weight=cfg['grounding']['loss_weight'],bbox_loss=cfg['grounding']['bbox_loss'])
        else:
            if cfg['grounding'].get('loss_weight')!=0:
                raise ValueError(f'Aligned {name} has no BBox loss')
            result['grounding_supervision']=dict(enabled=False,loss_weight=0.0)
        if name in TEMPORAL_OPENPI_MODELS:
            from .history_length import validate_temporal_config
            result['temporal_history']=validate_temporal_config(name,cfg)
    if name in TARGET_TRAJECTORY_MODELS:
        from .target_trajectory import validate_assets
        result['target_trajectory_supervision']=validate_assets(
            ROOT,cfg['target_trajectory'],hashes,loss_weight=TARGET_AUX_WEIGHT_VALUES.get(name,0.1))
    if name in OMNI_DIRECTION_MODELS:
        from .omni_direction import validate_assets
        result['omni_direction_supervision']=validate_assets(ROOT,cfg['omni_direction'],hashes)
    return result


def snapshot_contract(name, output, observation, *, resume=False):
    if observation not in ('erp','perspective'):raise ValueError('Unknown observation mode')
    contract=validate_training_data(name)
    contract['observation']=observation
    cfg=config_for(name);output=Path(output)
    path=output/'data_contract.json'
    if path.exists() and json.loads(path.read_text())!=contract:
        raise ValueError('Run data/normalization contract changed; use a new output directory')
    if not resume and (output/'summary.json').exists():raise FileExistsError(output)
    output.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(contract,indent=2)+'\n')
    normalization=output/'normalization.json'
    source=(ROOT/cfg['action']['normalization']['statistics']).read_bytes()
    if normalization.exists() and normalization.read_bytes()!=source:
        raise ValueError('Cannot replace normalization in an existing run')
    normalization.write_bytes(source)
    if name in TARGET_TRAJECTORY_MODELS:
        target_stats=output/'target_normalization.json'
        source=(ROOT/cfg['target_trajectory']['statistics']).read_bytes()
        if target_stats.exists() and target_stats.read_bytes()!=source:
            raise ValueError('Cannot replace target normalization in an existing run')
        target_stats.write_bytes(source)
    return contract


def training_plan(name, *, stage, devices, observation='erp', batch=None, grad_accum=None,
                  lr=None, epochs=None, steps=None, val_samples=None, val_every=None,
                  output=None, resume=None, stop_after=None, profile=False,
                  peft_cached=False,feature_cache_dir=None,last_layers=4,feature_cache_disk=True):
    if name not in REGISTERED_MODELS:raise ValueError('Choose an independent VLA/WAM baseline')
    if name in (*ALIGNED_OPENPI_MODELS,'fastwam','openwam_alpha') and observation!='erp':
        raise ValueError(f'{name} aligned protocol requires ERP observations')
    if name in ALIGNED_TRAINING_MODELS and peft_cached:
        raise ValueError(f'{name} matched protocol requires full fine-tuning, not --peft-cached')
    if last_layers<1:raise ValueError('last_layers must be positive')
    if not feature_cache_disk and not peft_cached:
        raise ValueError('--no-feature-cache-disk requires --peft-cached')
    cfg=config_for(name);t=cfg['training'];contract=validate_training_data(name)
    if stage not in ('overfit','mini100','mini1000','full'):raise ValueError('Unknown training stage')
    if devices<1:raise ValueError('At least one GPU required')
    if profile and not stop_after:
        raise ValueError('Profiling requires a bounded --stop-after')
    batch=t['per_gpu_batch'] if batch is None else batch
    accum=(t['gradient_accumulation'] if stage=='full' else 1) if grad_accum is None else grad_accum
    if min(batch,accum)<1:raise ValueError('Batch and accumulation must be positive')
    global_batch=batch*devices*accum
    single_epoch=name in ALIGNED_TRAINING_MODELS and stage=='full'
    if epochs is not None and not 0<epochs<=t['max_epochs']:
        raise ValueError('Epoch budget exceeds configured protocol')
    if single_epoch:
        if (t.get('budget')!='single_epoch_without_replacement' or
            t.get('final_batch')!='masked_padding' or
            t['max_steps']!=math.ceil(contract['N_train_samples']/t['global_batch'])):
            raise ValueError(f'{name} config must describe exactly one complete training epoch')
        expected_steps=math.ceil(contract['N_train_samples']/global_batch)
        if (epochs is not None and epochs!=1) or (steps is not None and steps!=expected_steps):
            raise ValueError(f'{name} full training requires exactly one epoch ({expected_steps} updates)')
        steps=expected_steps
    elif steps is None:
        if stage=='full':
            # Full runs stop at the configured optimizer-update budget. An
            # explicit epoch request remains available for separate experiments.
            steps=(t['max_steps'] if epochs is None else
                   int(math.ceil(epochs*math.ceil(contract['N_train_samples']/global_batch))))
        else:
            steps={'overfit':30,'mini100':100,'mini1000':1000}[stage]
    val_samples=(t['validation_samples'] if stage=='full' else 2 if stage=='overfit' else 16) if val_samples is None else val_samples
    val_every=(t['checkpoint_every_steps'] if stage=='full' else steps if stage=='overfit' else 100) if val_every is None else val_every
    if min(steps,val_samples,val_every)<1:raise ValueError('Steps and validation sizes must be positive')
    if stage=='full' and not single_epoch and steps>t['max_steps']:
        raise ValueError(f"Full training is capped at {t['max_steps']} optimizer updates")
    if stage=='full' and global_batch!=t['global_batch'] and not profile:
        raise ValueError(f"Full training requires global batch {t['global_batch']}")
    lr=t['lr'] if lr is None else lr
    default_output=(str(Path(cfg['evaluation']['finetuned_selection']).parent)
                    if name in ('pi0','pi05',*NO_REFERENCE_BASELINES,'omtrackvla','fastwam','openwam_alpha','pi05_ours_only_ERP','pi05_ours_only_Bbox','pi05_ours_only_bbox_history','pi05_only_history',*SPHERE_POS_MODELS,*TARGET_TRAJECTORY_MODELS) and stage=='full' else f'runs/panouav_e/{name}_{observation}_{stage}')
    default_output=default_output.format(observation=observation)
    out=Path(output or default_output).resolve()
    python=cfg['model']['python']
    common=['--steps',str(steps),'--grad-accum',str(accum),'--lr',str(lr),
            '--limit-samples','0' if stage=='full' else str(cfg['smoke']['training_samples']),
            '--val-every',str(val_every),'--val-samples',str(val_samples),
            '--observation',observation,'--output',str(out)]
    if stage=='overfit':common+=['--overfit']
    if single_epoch:common+=['--single-epoch']
    if profile:common+=['--profile']
    if peft_cached:
        common+=['--peft-cached','--last-layers',str(last_layers),
                 '--feature-cache-dir',str(Path(feature_cache_dir or out/'feature_cache').resolve())]
        if not feature_cache_disk:common+=['--no-feature-cache-disk']
    if resume:common+=['--resume',str(Path(resume).resolve())]
    if stop_after is not None:
        if name not in REGISTERED_MODELS:
            raise ValueError('Graceful --stop-after is not implemented for this model')
        if not 0<stop_after<=steps:raise ValueError('stop-after must lie inside the planned budget')
        common+=['--stop-after',str(stop_after)]
    if name in OPENPI_MODELS:
        command=[python,str(ROOT/'tools/train_openpi_panouav.py'),'--model',name,
                 '--batch',str(batch*devices),'--fsdp-devices',str(devices),*common]
    else:
        command=[python,'-m','torch.distributed.run','--standalone','--nproc_per_node='+str(devices)]
        if name=='uninavid':
            command += [str(ROOT/'tools/train_uninavid_panouav.py'),'--deepspeed',
                        str(ROOT/'model/01_vla/uninavid/scripts/zero2.json')]
        elif name=='omtrackvla':
            command += [str(ROOT/'tools/train_omtrackvla_panouav.py'),'--vision-microbatch',str(4 if peft_cached else t.get('vision_microbatch',1))]
        elif name in ('fastwam','openwam_alpha'):
            command += [str(ROOT/'tools/train_wam_matched.py'),'--model',name]
        else:
            command += [str(ROOT/'tools/train_wam_panouav.py'),'--model',name,
                        '--reconstruction-weight',str(t['reconstruction_weight']),
                        '--training-objective',t.get('training_objective','joint'),
                        '--inference-steps','10']
            # Profile runs used for migration/recovery qualification must save the
            # same optimizer, scheduler, RNG and sampler cursor as formal runs.
            command+=['--save-state']
            if t.get('activation_cpu_offload'):command+=['--activation-cpu-offload']
            if t.get('optimizer_cpu_offload'):command+=['--optimizer-cpu-offload']
        command += ['--batch',str(batch),*common]
    return dict(**contract,stage=stage,profile=profile,benchmark_eligible=not profile,
                **({'feature_cache_disk':False} if not feature_cache_disk else {}),
                peft_cached=peft_cached,last_trainable_layers=last_layers if peft_cached and name not in OPENPI_MODELS else None,
                peft_method=('action_expert_lora_rank32_all18_layers' if name in OPENPI_MODELS else 'last_layers') if peft_cached else None,
                stop_after=stop_after,observation=observation,devices=devices,per_gpu_batch=batch,
                gradient_accumulation=accum,global_batch=global_batch,steps=steps,
                **({'data_loader':t['data_loader']} if 'data_loader' in t else {}),
                protocol_global_batch=t['global_batch'],
                batch_size_profile_override=bool(profile and global_batch!=t['global_batch']),
                nominal_epochs=1.0 if single_epoch else steps*global_batch/contract['N_train_samples'],lr=lr,
                **(dict(sampling='single_permutation_masked_tail',planned_real_samples=contract['N_train_samples'],
                        padding_slots=steps*global_batch-contract['N_train_samples'],
                        last_update_real_samples=contract['N_train_samples']-(steps-1)*global_batch)
                   if single_epoch else {}),
                val_samples=min(val_samples,contract['N_val_samples']),val_every_steps=val_every,
                val_subset='fixed evenly spaced indices; identical for every model',
                native_backend=t['distributed_backend'],output=str(out),command=command,
                status=cfg['model']['status'],full_ft_verified=t['full_finetune_verified'])


def resource_context():
    """Report the container limit; host RAM alone overstates offload capacity."""
    result={}
    for name in ('max','current','events'):
        path=Path('/sys/fs/cgroup')/('memory.'+name)
        if path.exists():
            value=path.read_text().strip()
            result['cgroup_memory_'+name]=int(value) if value.isdigit() else value
    return result
