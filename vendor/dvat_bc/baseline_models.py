"""Trainable temporal BC and explicitly named D-VAT actor BC adaptation.

Neither implementation receives current target ground truth. Only the declared
first-frame target crop and class, measured own velocity and causal RGB enter.
"""
import numpy as np
import torch
from torch import nn


class SmallSpatialCNN(nn.Module):
    def __init__(self):
        super().__init__()
        blocks=[]
        for a,b,k,s in [(3,16,7,4),(16,32,5,2),(32,64,3,2),(64,128,3,2)]:
            blocks.extend([nn.Conv2d(a,b,k,s,k//2),nn.GroupNorm(8,b),nn.ReLU()])
        self.net=nn.Sequential(*blocks,nn.AdaptiveAvgPool2d((2,4)),nn.Flatten(),nn.Linear(1024,256),nn.ReLU())
    def forward(self,x):return self.net(x)


class TemporalBC(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=SmallSpatialCNN()
        self.temporal=nn.GRUCell(257,256)
        self.state=nn.Sequential(nn.Linear(3,32),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(256+256+32+3,512),nn.ReLU(),nn.Linear(512,30))
    def forward(self,images,reference,state,valid,offsets,kind):
        batch,frames=images.shape[:2]
        features=self.encoder(images.flatten(0,1)).reshape(batch,frames,256)
        hidden=torch.zeros((batch,256),device=images.device,dtype=features.dtype)
        for i in range(frames):
            proposed=self.temporal(torch.cat([features[:,i],offsets[:,i,None].to(features.dtype)],-1),hidden)
            hidden=torch.where(valid[:,i,None],proposed,hidden)
        ref=self.encoder(reference)
        return self.head(torch.cat([hidden,ref,self.state(state),kind],-1)).reshape(batch,10,3)


class DenseMlp(nn.Module):
    """Official D-VAT two-ReLU MLP topology, reimplemented without old SB3."""
    def __init__(self,input_dim,hidden_dim=512):
        super().__init__()
        self.first=nn.Linear(input_dim,hidden_dim)
        self.second=nn.Linear(hidden_dim,hidden_dim)
    def forward(self,x):
        a=torch.relu(self.first(x))
        return torch.relu(self.second(a))


class DVATBC(nn.Module):
    """Supervised D-VAT actor architecture adaptation; this is not SAC training.

    Retains trainable ImageNet ResNet18 per-frame encoder, concatenation of
    three RGB features, 512 projection and official two-ReLU dense MLP. Adds public
    first-frame reference, own velocity and kind conditioning, replaces native
    thrust/angular-rate outputs with an unbounded normalized 10x3 velocity head.
    """
    def __init__(self,pretrained=False):
        super().__init__()
        from torchvision.models import resnet18,ResNet18_Weights
        resnet=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.encoder=nn.Sequential(*list(resnet.children())[:-1],nn.Flatten())
        self.projection=nn.Sequential(nn.Linear(3*512,512),nn.ReLU())
        self.condition=nn.Sequential(nn.Linear(512+512+3+3,512),nn.ReLU())
        self.latent=DenseMlp(512)
        self.output=nn.Linear(512,30)
        self.register_buffer('image_mean',torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('image_std',torch.tensor([.229,.224,.225])[None,:,None,None])
    def encode(self,x):return self.encoder((x-self.image_mean)/self.image_std)
    def forward(self,images,reference,state,valid,offsets,kind):
        b,t=images.shape[:2]
        features=self.encode(images.flatten(0,1)).reshape(b,t,512)
        features=features*valid[:,:,None]
        visual=self.projection(features.flatten(1))
        combined=self.condition(torch.cat([visual,self.encode(reference),state,kind],-1))
        return self.output(self.latent(combined)).reshape(b,10,3)


def build_model(name,pretrained=False):
    if name=='temporal_bc':return TemporalBC()
    if name=='dvat_bc':return DVATBC(pretrained=pretrained)
    raise ValueError(name)


def kind_index(text):
    prefix=text.split('designated',1)[0].lower()
    if 'vehicle' in prefix:return 0
    if 'human' in prefix:return 1
    if 'uav' in prefix:return 2
    raise ValueError('Unknown declared target kind: '+prefix)


def collate(samples):
    out={}
    for key in ('images','reference_image','state','history_valid_mask','history_time_offsets'):
        out[key]=torch.from_numpy(np.stack([s[key] for s in samples]))
    out['kind']=torch.nn.functional.one_hot(torch.tensor([kind_index(s['language']) for s in samples]),3).float()
    for key in ('actions','action_mask'):
        if key in samples[0]:out[key]=torch.from_numpy(np.stack([s[key] for s in samples]))
    return out


def model_inputs(batch,device,center,scale):
    images=batch['images'].to(device,non_blocking=True).permute(0,1,4,2,3).float().div_(255)
    reference=batch['reference_image'].to(device,non_blocking=True).permute(0,3,1,2).float().div_(255)
    state=(batch['state'].to(device,non_blocking=True).float()-center)/scale
    valid=batch['history_valid_mask'].to(device,non_blocking=True).bool()
    offsets=batch['history_time_offsets'].to(device,non_blocking=True).float()
    kind=batch['kind'].to(device,non_blocking=True).float()
    return images,reference,state,valid,offsets,kind


def load_predict(selection_file,device='cuda'):
    import json
    from pathlib import Path
    selection=json.loads(Path(selection_file).read_text())
    assert selection['split']=='val' and selection['training_completed']
    assert selection['model'] in ('temporal_bc','dvat_bc')
    artifact=torch.load(selection['checkpoint'],map_location='cpu',weights_only=True)
    model=build_model(selection['model'])
    model.load_state_dict(artifact['model'],strict=True);model.to(device).eval()
    center=torch.tensor(selection['normalization_center'],device=device,dtype=torch.float32)
    scale=torch.tensor(selection['normalization_scale'],device=device,dtype=torch.float32)
    @torch.inference_mode()
    def predict(samples):
        inputs=model_inputs(collate(samples),device,center,scale)
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=str(device).startswith('cuda')):
            normalized=model(*inputs)
        physical=normalized.float()*scale+center
        return physical.cpu().numpy()
    return predict,selection
