# PanoUAV-E adaptation
"""PanoUAV-E adaptation: small native WAM interface changes, no core replacement.

Full FT is an explicit opt-in. It opens native pretrained components and adds
the documented VAE reconstruction objective in wam_full_ft.py.
"""
import torch
from .common import parameter_report,replace_linear


def adapt_fastwam(model):
    if type(model).__name__ != 'FastWAM':raise TypeError('Only audited FastWAM Base supported')
    total=sum(p.numel() for p in model.parameters())
    old=replace_linear(model.action_expert,'action_encoder',in_features=3)
    old+=replace_linear(model.action_expert,'head',out_features=3)
    model.action_expert.action_dim=3
    model.panouav_e_xyz=True
    report=parameter_report(model,original_total=total,original_decoder=old,
                            decoder=[model.action_expert.action_encoder,model.action_expert.head])
    report['full_ft_status']='blocked: official VAE/T5 no_grad and DiT-only optimizer; do not silently freeze or use LoRA'
    return report


def adapt_openwam(model):
    action=model.action_backbone
    if type(action).__name__!='ActionDiT':raise TypeError('Only audited separate ActionDiT supported')
    total=sum(p.numel() for p in model.parameters())
    old=replace_linear(action,'action_encoder',in_features=3)
    old+=replace_linear(action,'action_decoder',out_features=3)
    action.action_dim=3  # architecture.action_dim is a read-only property of this module
    # Keep the pretrained proprio projection and pad observed XYZ into native state width.
    report=parameter_report(model,original_total=total,original_decoder=old,
                            decoder=[action.action_encoder,action.action_decoder])
    report['inference_kwargs']={'action_num_frames':26,'num_frames':9}
    report['full_ft_status']='blocked: prepare_inputs/preprocess no_grad plus frozen VAE/T5; gradient coverage required'
    return report


def pad_proprio(x,width):
    if x.shape[-1]!=3 or width<3:raise ValueError('Expected XYZ state and width>=3')
    return torch.nn.functional.pad(x,(0,width-3))


def fastwam_sample(sample,normalizer,*,proprio_dim=8):
    if 'future_video' not in sample:raise ValueError('WAM training requires explicitly separated future-video supervision')
    video=torch.as_tensor(sample['future_video'].copy()).permute(3,0,1,2).float()/127.5-1
    action=torch.from_numpy(normalizer.normalize(sample['actions']))
    state=pad_proprio(torch.from_numpy(state_normalizer(normalizer).normalize(sample['state'])),proprio_dim)
    return {'video':video,'prompt':sample['language'],'action':action,
            'action_is_pad':~torch.as_tensor(sample['action_mask']),
            'image_is_pad':~torch.as_tensor(sample['future_video_mask']),
            'proprio':state.unsqueeze(0)}


def openwam_sample(sample,normalizer,*,state_dim=80):
    from PIL import Image
    if 'future_video' not in sample:raise ValueError('Missing training-only video supervision')
    return {'video':[Image.fromarray(x) for x in sample['future_video']],
            'prompt':sample['language'],'action':torch.from_numpy(normalizer.normalize(sample['actions'])),
            'action_mask':torch.as_tensor(sample['action_mask']),
            'video_mask':torch.as_tensor(sample['future_video_mask']),
            'proprio':pad_proprio(torch.from_numpy(state_normalizer(normalizer).normalize(sample['state'])),state_dim)}



def state_normalizer(normalizer):
    from panouav_e.normalization import ActionNormalizer
    return ActionNormalizer(dict(normalizer.stats,actions=normalizer.stats['state']),normalizer.mode)


def load_fastwam(root,device='cuda',*,full_finetune=False):
    """Strict native checkpoint reconstruction before replacing only XYZ projections."""
    from pathlib import Path
    import sys,os,yaml
    root=Path(root)
    sys.path.insert(0,str(root/'model/03_wam/fastwam/src'))
    os.environ['DIFFSYNTH_MODEL_BASE_PATH']=str(root/'checkpoints_pretrained/03_wam/fastwam/dependencies')
    os.environ['DIFFSYNTH_SKIP_DOWNLOAD']='true'
    from fastwam.models.wan22.fastwam import FastWAM
    cfg=yaml.safe_load((root/'model/03_wam/fastwam/configs/model/fastwam.yaml').read_text())
    video=cfg['video_dit_config'];action=cfg['action_dit_config']
    video.update(action_dim=7,use_gradient_checkpointing=False)
    action.update(action_dim=7,use_gradient_checkpointing=False)
    model=FastWAM.from_wan22_pretrained(device='cpu',torch_dtype=torch.bfloat16,
        video_dit_config=video,action_dit_config=action,skip_dit_load_from_pretrain=True,
        load_text_encoder=True,tokenizer_max_len=512,proprio_dim=8,mot_checkpoint_mixed_attn=False,
        action_train_shift=1.,action_infer_shift=1.)
    weights=torch.load(root/'checkpoints_pretrained/03_wam/fastwam/libero_uncond_2cam224.pt',
                       map_location='cpu',weights_only=True,mmap=True)
    model.mot.load_state_dict(weights['mot'],strict=True)
    model.proprio_encoder.load_state_dict(weights['proprio_encoder'],strict=True)
    del weights
    report=adapt_fastwam(model)
    # Preserve the officially frozen components; report the exception explicitly.
    model.vae.requires_grad_(False);model.text_encoder.requires_grad_(False)
    report.update(parameter_report(model))
    model.to(device=device,dtype=torch.bfloat16);model.device=torch.device(device)
    if full_finetune:
        from .wam_full_ft import enable_full_finetuning
        enable_full_finetuning(model,'fastwam')
        report.update(parameter_report(model),full_ft_status='enabled; gradient audit required')
    return model,report


def load_openwam(root,device='cuda',*,full_finetune=False):
    from pathlib import Path
    import sys
    root=Path(root);sys.path.insert(0,str(root/'model/03_wam/openwam_alpha'))
    from openwam.train.utils.ckpt_model_loader import build_architecture_from_ckpt_dir
    import yaml
    task_cfg=yaml.safe_load((root/'configs/panouav_e/openwam_alpha.yaml').read_text())
    checkpoint_path=root/task_cfg['model']['checkpoint']
    _,model,cfg=build_architecture_from_ckpt_dir(str(checkpoint_path),weights_required=True)
    report=adapt_openwam(model)
    report.update(pretrained_checkpoint=str(checkpoint_path),
                  action_shape=[task_cfg['action']['horizon'],task_cfg['action']['dim']])
    if not full_finetune:
        model.freeze_modules(list(cfg.model.freeze))
    report.update(parameter_report(model))
    model.set_dtype_device(torch.bfloat16,torch.device(device))
    model.init_training_schedulers(1000)
    model.set_training_runtime(use_gradient_checkpointing=True,use_gradient_checkpointing_offload=False,
                               max_timestep_boundary=1.,min_timestep_boundary=0.)
    if full_finetune:
        from .wam_full_ft import enable_full_finetuning
        enable_full_finetuning(model,'openwam_alpha')
        report.update(parameter_report(model),full_ft_status='enabled; gradient audit required')
    return model,report
