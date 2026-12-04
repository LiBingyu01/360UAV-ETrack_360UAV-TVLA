# PanoUAV-E adaptation
"""Native OmTrackVLA planner and vision towers, with a masked XYZ velocity head.

The original planner checkpoint is loaded strictly BEFORE replacing its last
projection. No cached/detached vision features are used for full fine-tuning.
"""
from pathlib import Path
import importlib.util
import json
import sys

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from safetensors.torch import load_file

from panouav_e.dataset import policy_observation
from panouav_e.normalization import ActionNormalizer
from panouav_e.adapters.omtrackvla_reference import validate_policy_instruction
from panouav_e.peft_cache import TensorFeatureCache, frame_key, tensor_key, checkpoint_namespace


def native_module(root):
    repo = Path(root) / 'model/01_vla/omtrackvla'
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    name = '_panouav_omtrackvla_native'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, repo / 'model.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def parameter_count(module):
    return sum(p.numel() for p in module.parameters())


def load_planner(root):
    root = Path(root)
    base = root / 'checkpoints_pretrained/01_vla/omtrackvla'
    settings = json.loads((base / 'OmTrackVLA-0.6B/config.json').read_text())
    native = native_module(root)
    cfg = native.ModelConfig(
        llm_name=str(base / 'Qwen3-0.6B-tokenizer'), freeze_llm=False,
        n_waypoints=settings['n_waypoints'], max_time=settings['max_time'],
        beta_nav=settings['beta_nav'], use_angle_tvi=settings['use_angle_tvi'],
        use_tanh_actions=settings['use_tanh_actions'], alpha_xy=settings['alpha_xy'],
        llm_from_config=True, text_max_length=512)
    planner = native.OpenTrackVLA(cfg, vision_feat_dim=settings['vision_feat_dim'])
    weights = load_file(str(base / 'OmTrackVLA-0.6B/model.safetensors'), device='cpu')
    # HF wrapper adds precisely one model. prefix; reject every other mismatch.
    weights = {k.removeprefix('model.'): v for k, v in weights.items()}
    planner.load_state_dict(weights, strict=True)
    del weights
    original_total = parameter_count(planner)
    original_decoder = parameter_count(planner.planner)
    original_projection = parameter_count(planner.planner.mlp[-1])
    head = planner.planner
    head.mlp[-1] = nn.Linear(head.mlp[-1].in_features, 10 * 3)
    head.nw, head.ad, head.use_tanh = 10, 3, False
    planner.cfg.n_waypoints = 10
    planner.cfg.alpha_xy = None
    planner.alpha_task.fill_(1.)
    planner.requires_grad_(True)
    # These original optional branches are absent from the selected forward.
    # Keep them intact and report them; never add dummy losses to claim gradients.
    dormant = [name for name, _ in planner.named_parameters()
               if name.startswith(('tvi.angle_proj.', 'tvi.bbox_proj.'))]
    planner.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    report = dict(original_planner_params=original_total,
                  new_planner_params=parameter_count(planner),
                  original_decoder_params=original_decoder,
                  new_decoder_params=parameter_count(planner.planner),
                  original_final_projection_params=original_projection,
                  new_final_projection_params=parameter_count(head.mlp[-1]),
                  delta_params=parameter_count(planner)-original_total,
                  native_shape=[8, 3], final_shape=[10, 3],
                  native_channels=['x_displacement', 'y_displacement', 'yaw'],
                  final_channels=['vx_mps', 'vy_mps', 'vz_mps'],
                  strictly_loaded_original_checkpoint=True,
                  dormant_native_planner_parameters=dormant)
    return planner, report


def physical_action_loss_parts(prediction, target_mps, mask, center, scale):
    """Return a sum and denominator so DDP/accumulation use the global valid mean."""
    if prediction.shape != target_mps.shape or prediction.shape[-2:] != (10, 3):
        raise ValueError('Expected matching [B,10,3] XYZ targets and predictions')
    if mask.shape != prediction.shape[:-1] or mask.dtype != torch.bool:
        raise ValueError('Expected a boolean [B,10] validity mask')
    center=torch.as_tensor(center,device=prediction.device,dtype=torch.float32)
    scale=torch.as_tensor(scale,device=prediction.device,dtype=torch.float32)
    if center.shape!=(3,) or scale.shape!=(3,) or not torch.isfinite(scale).all() or not (scale>0).all():
        raise ValueError('Require finite positive XYZ normalization scales')
    # Index before subtraction so invalid future labels cannot propagate NaNs.
    valid_prediction=prediction[mask].float()*scale+center
    valid_target=target_mps[mask].float()
    if not torch.isfinite(valid_prediction).all() or not torch.isfinite(valid_target).all():
        raise FloatingPointError('Nonfinite valid action or target')
    return (valid_prediction-valid_target).abs().sum(),mask.sum()*3


def masked_action_loss(prediction,target_mps,mask,center=(0.,0.,0.),scale=(1.,1.,1.)):
    total,count=physical_action_loss_parts(prediction,target_mps,mask,center,scale)
    return total/count.clamp_min(1)


def prompt(sample):
    state = np.asarray(sample['state'], dtype=np.float32)
    if state.shape != (3,) or not np.isfinite(state).all():
        raise ValueError('Proprioception must be measured UAV XYZ velocity')
    return ('UAV measured velocity in fixed-heading body XYZ (m/s): '
            + ', '.join(f'{v:.3f}' for v in state) + '. '
            + validate_policy_instruction(sample['language']))


def pad_history(images):
    """Match dataset left padding during the first 31 closed-loop observations."""
    images = np.asarray(images)
    if images.ndim != 4 or not 1 <= len(images) <= 32:
        raise ValueError('OmTrackVLA expects 1..32 observed frames')
    if len(images) < 32:
        images = np.concatenate((np.repeat(images[:1], 32-len(images), axis=0), images), axis=0)
    return images


class DifferentiableVision(nn.Module):
    """Same DINOv3/SigLIP token extraction and grid pooling as upstream.

    The dataset supplies full-image letterboxed 384x384 frames. Processor
    normalization is retained, while further crop/resize is disabled.
    """
    def __init__(self, root, *, dino_path=None, microbatch=1):
        super().__init__()
        from transformers import AutoImageProcessor, AutoModel, SiglipVisionModel, SiglipImageProcessor
        root = Path(root)
        dino = Path(dino_path) if dino_path else root / 'checkpoints_pretrained/01_vla/omtrackvla/dinov3-vits16-pretrain-lvd1689m'
        siglip = root / 'checkpoints_pretrained/01_vla/omtrackvla/siglip-so400m-patch14-384'
        if not (dino / 'config.json').exists() or not any((dino / f).exists() for f in ('model.safetensors', 'model.safetensors.index.json')):
            raise FileNotFoundError('Required official DINOv3 ViT-S/16 weights are missing: '
                                    f'{dino}. Obtain authorized Hugging Face access or set OMTRACKVLA_DINO_PATH.')
        self.dino_proc = AutoImageProcessor.from_pretrained(dino, local_files_only=True)
        self.siglip_proc = SiglipImageProcessor.from_pretrained(siglip, local_files_only=True)
        self.dino = AutoModel.from_pretrained(dino, local_files_only=True)
        self.siglip = SiglipVisionModel.from_pretrained(siglip, local_files_only=True)
        if (self.dino.config.hidden_size, self.dino.config.patch_size,
            self.siglip.config.hidden_size, self.siglip.config.patch_size) != (384, 16, 1152, 14):
            raise ValueError('OmTrackVLA requires DINOv3 ViT-S/16 + SigLIP SO400M/14; do not substitute other backbones')
        self.register_tokens = int(self.dino.config.num_register_tokens)
        self.microbatch = int(microbatch)
        if self.microbatch < 1:
            raise ValueError('Vision microbatch must be positive')
        self.requires_grad_(True)
        native = native_module(root)
        self.grid_pool = native.grid_pool_tokens
        self.adapt_grid = native.adapt_siglip_grid

    def _encode(self, dino_pixels, siglip_pixels):
        td = self.dino(pixel_values=dino_pixels).last_hidden_state[:, 1+self.register_tokens:]
        side = int(td.shape[1]**.5)
        if side*side != td.shape[1]:
            raise ValueError('Expected native square DINO patch grid')
        ts = self.siglip(pixel_values=siglip_pixels).last_hidden_state
        ts = self.adapt_grid(ts, out_hw=(side, side))
        combined = torch.cat((td, ts), dim=-1)
        return (self.grid_pool(combined, side, side, out_tokens=4),
                self.grid_pool(combined, side, side, out_tokens=64))

    def forward(self, images):
        if images.ndim != 4 or images.shape[1:] != (384, 384, 3):
            raise ValueError('Expected full ERP/perspective frames letterboxed to [T,384,384,3]')
        device = next(self.parameters()).device
        coarse, fine = [], []
        for start in range(0, len(images), self.microbatch):
            frames = list(images[start:start+self.microbatch])
            d = self.dino_proc(images=frames, return_tensors='pt', do_resize=False,
                               do_center_crop=False)['pixel_values'].to(device)
            s = self.siglip_proc(images=frames, return_tensors='pt', do_resize=False)['pixel_values'].to(device)
            if self.training and torch.is_grad_enabled():
                c, f = checkpoint(self._encode, d, s, use_reentrant=False)
            else:
                c, f = self._encode(d, s)
            coarse.append(c); fine.append(f)
        return torch.cat(coarse), torch.cat(fine)


class OmTrackVLAPolicy(nn.Module):
    def __init__(self, planner, vision, normalizer, report):
        super().__init__()
        self.planner, self.vision, self.normalizer = planner, vision, normalizer
        self.param_report = dict(report)
        self.param_report.update(
            visual_params=parameter_count(vision),
            original_total_params=report['original_planner_params']+parameter_count(vision),
            new_total_params=parameter_count(self),
            trainable_params=sum(p.numel() for p in self.parameters() if p.requires_grad),
            trainable_ratio=sum(p.numel() for p in self.parameters() if p.requires_grad)/parameter_count(self))

    def forward(self, samples, actions=None, action_mask=None):
        observations = [policy_observation(s) for s in samples]
        coarse, fine, texts = [], [], []
        for original,sample in zip(samples,observations):
            images = pad_history(sample['images'])
            if getattr(self,'peft_cached',False):
                keys=[frame_key(original,i,prefix='omtrack-dino-siglip-384-v1') for i in range(len(sample['images']))]
                self.vision._frame_keys=[keys[0]]*(32-len(keys))+keys
            # Official training context: 31 previous frames + current fine frame.
            if len(images) != 32:
                raise ValueError('OmTrackVLA expects 31 history frames plus the current frame')
            c, f = self.vision(images)
            coarse.append(c[:-1].reshape(31*4, -1))
            fine.append(f[-1])
            texts.append(prompt(sample))
        lengths = [len(ids) for ids in self.planner.tokenizer(texts)['input_ids']]
        if max(lengths) > self.planner.cfg.text_max_length:
            raise ValueError('Instruction/proprioception exceeds configured token length; refuse silent truncation')
        device = next(self.parameters()).device
        coarse_idx = torch.arange(31, device=device).repeat_interleave(4).expand(len(samples), -1)
        fine_idx = torch.full((len(samples), 64), 31, dtype=torch.long, device=device)
        prediction = self.planner(torch.stack(coarse).float(), coarse_idx,
                                  torch.stack(fine).float(), fine_idx, texts)
        if prediction.shape != (len(samples), 10, 3) or not torch.isfinite(prediction).all():
            raise FloatingPointError('Invalid XYZ prediction')
        result = {'prediction': prediction}
        if actions is not None:
            if action_mask is None:
                raise ValueError('Training requires valid action masks')
            target = torch.as_tensor(np.asarray(actions), device=device)
            mask = torch.as_tensor(np.asarray(action_mask), device=device, dtype=torch.bool)
            total,count=physical_action_loss_parts(prediction,target,mask,
                self.normalizer.center,self.normalizer.scale)
            result.update(loss_sum=total,loss_count=count,loss=total/count.clamp_min(1))
        return result

    @torch.inference_mode()
    def predict(self, samples):
        device = next(self.parameters()).device
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            prediction = self(samples)['prediction']
        return self.normalizer.denormalize(prediction.float().cpu().numpy())


def load(root, *, device='cpu', statistics=None, dino_path=None, vision_microbatch=1,
         peft_cached=False,feature_cache_dir=None,last_layers=4,feature_cache_disk=True):
    import os
    root = Path(root)
    # Fail on missing dependencies before allocating the large planner.
    vision = DifferentiableVision(root, dino_path=dino_path or os.getenv('OMTRACKVLA_DINO_PATH'), microbatch=vision_microbatch)
    planner, report = load_planner(root)
    normalizer = ActionNormalizer(statistics or root / 'data/panouav_e/normalization.json', 'quantile', clip=False)
    model=OmTrackVLAPolicy(planner, vision, normalizer, report)
    model.peft_cached=peft_cached
    if peft_cached:
        if not 1<=last_layers<=len(planner.llm.layers):raise ValueError('Invalid last_layers')
        model.requires_grad_(False)
        planner.planner.requires_grad_(True)
        for layer in planner.llm.layers[-last_layers:]:layer.requires_grad_(True)
        planner.llm.gradient_checkpointing_disable()
        namespace=checkpoint_namespace(root,'checkpoints_pretrained/01_vla/omtrackvla','dino-siglip')
        if dino_path:namespace+='-'+tensor_key(np.frombuffer(str(dino_path).encode(),dtype=np.uint8).copy())[:12]
        model.feature_cache=TensorFeatureCache(Path(feature_cache_dir)/namespace if feature_cache_dir else None,
                                              disk=feature_cache_disk)
        original=vision.forward
        def cached_forward(images):
            vision.eval()
            keys=getattr(vision,'_frame_keys',None)
            if keys is None:keys=[tensor_key(x,prefix=namespace) for x in images]
            cached=[model.feature_cache.get(key) for key in keys]
            unique={key:i for i,(key,value) in enumerate(zip(keys,cached)) if value is None}
            if unique:
                indices=list(unique.values())
                with torch.no_grad():c,f=original(images[indices])
                fresh={key:{'coarse':c[j:j+1].to(torch.bfloat16).cpu(),
                            'fine':f[j:j+1].to(torch.bfloat16).cpu()} for j,key in enumerate(unique)}
                for key,value in fresh.items():model.feature_cache.put(key,value)
                cached=[value if value is not None else fresh[key] for key,value in zip(keys,cached)]
            device=next(vision.parameters()).device
            return tuple(torch.cat([value[name].to(device) for value in cached]) for name in ('coarse','fine'))
        vision.forward=cached_forward
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
        model.param_report.update(trainable_params=trainable,trainable_ratio=trainable/parameter_count(model),
                                  peft_cached=True,last_trainable_layers=last_layers)
    return model.to(device)
