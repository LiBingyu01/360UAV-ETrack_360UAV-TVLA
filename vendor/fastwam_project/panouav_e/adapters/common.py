# PanoUAV-E adaptation
"""PanoUAV-E adaptation: explicit action interfaces and parameter accounting."""
import torch
from torch import nn


def parameter_report(model, *, original_total=None, original_decoder=None, decoder=None):
    total=sum(p.numel() for p in model.parameters())
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    result=dict(total_parameters=total,trainable_parameters=trainable,trainable_ratio=trainable/total)
    if original_total is not None:result.update(original_total_parameters=original_total,delta_parameters=total-original_total)
    if original_decoder is not None:result['original_decoder_parameters']=original_decoder
    if decoder is not None:result['new_decoder_parameters']=sum(p.numel() for m in decoder for p in m.parameters())
    return result


def replace_linear(module, name, *, in_features=None, out_features=None):
    old=getattr(module,name)
    if not isinstance(old,nn.Linear):raise TypeError(f'{name} must be a native Linear')
    new=nn.Linear(in_features or old.in_features,out_features or old.out_features,bias=old.bias is not None,
                  device=old.weight.device,dtype=old.weight.dtype)
    setattr(module,name,new)
    return sum(p.numel() for p in old.parameters())


def masked_mse(prediction,target,valid):
    if prediction.shape!=target.shape or prediction.shape[-2:]!=(25,3):
        raise ValueError('Expected [B,25,3] physical XYZ targets')
    if valid.shape!=prediction.shape[:-1]:raise ValueError('Incorrect action mask')
    if not valid.any():raise ValueError('No valid action target')
    error=(prediction.float()-target.float()).square()
    return (error*valid[...,None]).sum()/(valid.sum()*3)


def assert_gradient_coverage(model):
    missing=[];nonfinite=[]
    for name,param in model.named_parameters():
        if not param.requires_grad:continue
        if param.grad is None:missing.append(name)
        elif not torch.isfinite(param.grad).all():nonfinite.append(name)
    if missing or nonfinite:
        raise RuntimeError(f'Full-FT gradient audit failed: missing={missing[:20]}, nonfinite={nonfinite[:20]}')

