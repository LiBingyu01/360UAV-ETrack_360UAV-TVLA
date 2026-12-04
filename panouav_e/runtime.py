# PanoUAV-E adaptation
"""PanoUAV-E adaptation: audited environments and validation-selected policy loading."""
from pathlib import Path
import json,os,sys,hashlib
import numpy as np
import yaml
from .dataset import policy_observation
from .history import selected_history_config
from .action_protocol import ALIGNED_OPENPI_MODELS, ALIGNED_PI05_MODELS, ERP_GRID_MODELS, SPHERE_POS_MODELS, BBOX_SUPERVISED_MODELS, TEMPORAL_OPENPI_MODELS, action_horizon, ours_action_supervision_contract
from .action_protocol import TARGET_TRAJECTORY_MODELS, OMNI_DIRECTION_MODELS
from .action_protocol import ALIGNED_PI0_MODELS, TARGET_AUX_WEIGHT_VALUES
from .history_length import model_source_root, validate_temporal_config

ROOT=Path(__file__).resolve().parents[1]


def config_for(name):
    path=ROOT/'configs/panouav_e'/f'{name}.yaml'
    if not path.exists():raise ValueError(f'Unknown model {name}')
    return yaml.safe_load(path.read_text())


def ensure_environment(name):
    python=Path(config_for(name)['model']['python'])
    # Resolve the executable symlink, but also compare the venv prefix.
    if str(Path(sys.prefix))!=str(python.parent.parent):
        if not python.exists():raise RuntimeError(f'Missing audited environment: {python}')
        os.execv(str(python),[str(python),*sys.argv])


def selected_checkpoint(name,selection=None,*,allow_mini=False,observation='erp'):
    cfg=config_for(name)
    if cfg['model']['status'].startswith('blocked') or not cfg['model']['independent_baseline']:
        raise RuntimeError(f"{name}: {cfg['model']['status']}; consult docs/panouav_e_model_audit.md")
    path=selection or cfg['evaluation']['finetuned_selection']
    if not path:raise ValueError('No validation-selected fine-tuned checkpoint configured. Pretrained zero-shot is disabled.')
    # PanoUAV-E adaptation: match the unified launcher's standard run directory.
    path=Path(str(path).format(observation=observation));path=path if path.is_absolute() else ROOT/path
    if not path.is_file():
        raise FileNotFoundError(f'No completed validation selection at {path}; finish training or pass --selection')
    record=json.loads(path.read_text())
    if record.get('split')!='val' or record.get('model')!=name:raise ValueError('Checkpoint selection must use this model and Val only')
    if record.get('mini_run',True) and not allow_mini:raise ValueError('Mini/smoke checkpoint is not eligible for the main benchmark; use --allow-mini only for smoke.')
    if record.get('observation')!=observation:raise ValueError('Train/evaluation observation modes differ; select the matching fine-tuned run')
    if name=='omtrackvla':
        from .omtrack_protocol import action_contract
        from .adapters.omtrackvla_reference import AppearanceReferences
        if record.get('action_shape')!=[10,3] or record.get('action_supervision')!=action_contract():
            raise ValueError('OmTrackVLA checkpoint requires the aligned 10-step physical MAE protocol')
        references=AppearanceReferences(record['target_reference_path'])
        if references.contract()!=record.get('target_reference'):
            raise ValueError('OmTrackVLA checkpoint target reference annotations changed')
    if name in ('fastwam','openwam_alpha') and record.get('training_objective')=='sampled_action_mae':
        from .wam_protocol import input_contract
        from .visual_reference import reference_contract
        if (record.get('action_shape')!=[10,3] or record.get('action_supervision')!=ours_action_supervision_contract()
                or record.get('image_preprocessing')!=input_contract() or record.get('visual_reference')!=reference_contract()):
            raise ValueError('Selected WAM checkpoint has incompatible action/reference contracts')
    if name in ALIGNED_OPENPI_MODELS:
        from .visual_reference import model_reference_contract
        from .panorama_grounding import model_panorama_input_contract
        if record.get('visual_reference')!=model_reference_contract(name):
            raise ValueError(f'Selected {name} checkpoint has a different visual reference contract')
        expected_image_contract = model_panorama_input_contract(name)
        if record.get('image_preprocessing')!=expected_image_contract:
            raise ValueError(f'Selected {name} checkpoint does not use its current image/position contract')
        if (record.get('action_shape')!=[10,3] or
            record.get('action_supervision')!=ours_action_supervision_contract()):
            raise ValueError(f'Selected {name} checkpoint must use the 10-step action MAE contract')
        if name not in BBOX_SUPERVISED_MODELS and record.get('grounding_supervision')!=dict(enabled=False,loss_weight=0.0):
            raise ValueError(f'Selected {name} checkpoint must use the aligned no-BBox protocol')
        if name in ('pi05_ours_only_Bbox','pi05_ours_only_bbox_history'):
            from .training_protocol import validate_training_data
            if record.get('grounding_supervision')!=validate_training_data(name)['grounding_supervision']:
                raise ValueError('Selected BBox-only checkpoint must use the configured BBox supervision')
        if name in TEMPORAL_OPENPI_MODELS:
            if record.get('temporal_history')!=validate_temporal_config(name,cfg):
                raise ValueError('Selected history checkpoint lacks the audited temporal input contract')
    # PanoUAV-E adaptation: normalization is part of the selected policy artifact.
    if name in TARGET_TRAJECTORY_MODELS:
        from .target_trajectory import supervision_config, sha256
        target_contract=record.get('target_trajectory_supervision',{})
        if any(target_contract.get(k)!=v for k,v in supervision_config(
                loss_weight=TARGET_AUX_WEIGHT_VALUES.get(name,0.1)).items()):
            raise ValueError('Selected target auxiliary checkpoint has incompatible supervision')
        if sha256(record['target_normalization']) != target_contract.get('normalization_sha256'):
            raise ValueError('Selected target normalization changed')
    if name in OMNI_DIRECTION_MODELS:
        from .omni_direction import supervision_config
        direction_contract = record.get('omni_direction_supervision', {})
        if any(direction_contract.get(k) != v for k, v in supervision_config().items()):
            raise ValueError('Selected omni-direction checkpoint has incompatible supervision')
    normalization=Path(record['normalization'])
    if record.get('normalization_sha256') and hashlib.sha256(normalization.read_bytes()).hexdigest()!=record['normalization_sha256']:
        raise ValueError('Selected checkpoint normalization changed')
    return record


def load_policy(name,selection=None,*,allow_mini=False,observation='erp'):
    record=selected_checkpoint(name,selection,allow_mini=allow_mini,observation=observation)
    checkpoint=Path(record['checkpoint'])
    statistics=json.loads(Path(record['normalization']).read_text())
    if name in ALIGNED_OPENPI_MODELS:
        from .adapters.openpi import configure_imports,prepare_batch
        configure_imports(ROOT,name)
        import jax
        from flax import nnx
        import orbax.checkpoint as ocp
        from openpi.models.pi0_config import Pi0Config
        import openpi.models.pi0_config as pi0_config_module
        expected_source=(model_source_root(ROOT,name)/'src/openpi/models/pi0_config.py').resolve()
        actual_source=Path(pi0_config_module.__file__).resolve()
        if actual_source!=expected_source:
            raise RuntimeError(f'Wrong OpenPI source for {name}: {actual_source}; expected {expected_source}')
        print(f'OPENPI_IMPORT model={name} pi0_config={actual_source}',flush=True)
        config_kwargs=dict(action_dim=3,action_horizon=action_horizon(name),pi05=name in ALIGNED_PI05_MODELS,max_token_len=384,
                           action_expert_variant='gemma_300m_lora' if record.get('peft_cached') else 'gemma_300m')
        if name in SPHERE_POS_MODELS:
            config_kwargs['sphere_position']=True
        if name in ALIGNED_OPENPI_MODELS:
            if name not in ALIGNED_PI0_MODELS:config_kwargs['spatial_grounding']=name in BBOX_SUPERVISED_MODELS
            config_kwargs['image_resolution']=(224,448)
            from .normalization import ActionNormalizer
            normalizer=ActionNormalizer(statistics,'quantile')
            config_kwargs.update(action_loss='sampled_action_mae',action_loss_scale=tuple(normalizer.scale),
                                 denoising_steps=record['action_supervision']['denoising_steps'])
        if name in TEMPORAL_OPENPI_MODELS:
            config_kwargs.update(temporal_history=True,history_length=record['temporal_history']['history_length'],history_token_count=128,
                                 history_image_resolution=(224,448))
        if name in TARGET_TRAJECTORY_MODELS:
            config_kwargs.update(target_trajectory=True,target_trajectory_hidden_dim=256)
        if name in OMNI_DIRECTION_MODELS:
            config_kwargs.update(omni_direction=True,omni_direction_hidden_dim=256)
        cfg=Pi0Config(**config_kwargs)
        # Restore through host arrays so an 8-GPU FSDP training checkpoint can
        # be evaluated on one GPU without retaining its old device topology.
        reference=nnx.state(nnx.eval_shape(cfg.create,jax.random.key(0))).to_pure_dict()
        with ocp.PyTreeCheckpointer() as cp:
            weights=cp.restore(checkpoint,args=ocp.args.PyTreeRestore(item=reference,
                restore_args=jax.tree.map(lambda _:ocp.ArrayRestoreArgs(restore_type=np.ndarray),reference)))
        if 'params' in weights:weights=weights['params']
        model=cfg.load(weights);model.eval();graph,params=nnx.split(model)
        # Orbax restores via host arrays for portability; keep weights resident
        # for deployment instead of transferring the full model on every call.
        params=jax.device_put(params)
        del weights,model
        def infer(p,obs):return nnx.merge(graph,p).sample_actions(jax.random.key(17),obs,num_steps=10)
        infer=jax.jit(infer)
        def predict(samples):
            obs,_,_,normalizer=prepare_batch(ROOT,name,[policy_observation(s) for s in samples],statistics=statistics)
            return normalizer.denormalize(np.asarray(infer(params,obs)))
    elif name=='omtrackvla':
        # PanoUAV-E adaptation: separate identity and strict full-policy restore.
        import torch
        from .adapters.omtrackvla import load
        model=load(ROOT,device='cpu',statistics=statistics)
        weights=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
        model.load_state_dict(weights,strict=True);del weights
        model.to('cuda');model.eval()
        def predict(samples):return model.predict([policy_observation(s) for s in samples])
    elif name=='uninavid':
        import torch
        from .adapters.uninavid import load
        from .normalization import ActionNormalizer
        history=selected_history_config(name,config_for(name)['observation'],record)
        model=load(ROOT,device='cpu',history_sampling=history['history_sampling'])
        model.normalizer=ActionNormalizer(statistics,'zscore')
        weights=torch.load(checkpoint/'pytorch_model.bin',map_location='cpu',weights_only=True,mmap=True)
        model.load_state_dict(weights,strict=True);del weights
        model.to('cuda');model.eval()
        def predict(samples):return model.predict([policy_observation(s) for s in samples])
    elif name in ('fastwam','openwam_alpha') and record.get('training_objective')=='sampled_action_mae':
        import torch
        from .adapters.wam_matched import load
        model,_=load(ROOT,name,device='cuda',statistics=statistics)
        weights=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
        model.load_state_dict(weights,strict=True);del weights
        model.eval()
        def predict(samples):return model.predict([policy_observation(s) for s in samples])
    elif name in ('fastwam','openwam_alpha'):
        import torch
        torch.backends.cuda.matmul.allow_tf32=record.get('allow_tf32',True)
        torch.backends.cudnn.allow_tf32=record.get('allow_tf32',True)
        from .adapters.wam import load_fastwam,load_openwam
        from .adapters.wam_full_ft import FullFTWAM,predict_actions
        from .normalization import ActionNormalizer
        normalizer=ActionNormalizer(statistics,'minmax' if name=='fastwam' else 'quantile')
        native,_=(load_fastwam if name=='fastwam' else load_openwam)(ROOT,device='cpu',full_finetune=True)
        model=FullFTWAM(native,name,normalizer,reconstruction_weight=record['reconstruction_weight'],
                       training_objective=record.get('training_objective','joint'))
        weights=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
        model.load_state_dict(weights,strict=True);del weights
        model.to('cuda');model.eval()
        if name=='fastwam':native.device=torch.device('cuda')
        else:native.set_dtype_device(torch.bfloat16,torch.device('cuda'))
        def predict(samples):
            return predict_actions(native,name,normalizer,samples,steps=record.get('inference_steps',10))
    else:raise RuntimeError(f'{name} has no validated full-FT checkpoint loader')
    return predict,record
