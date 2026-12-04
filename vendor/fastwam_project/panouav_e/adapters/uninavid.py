# PanoUAV-E adaptation
"""PanoUAV-E adaptation: native Uni-NaVid video/LLM with a continuous final head."""
from pathlib import Path
import sys
import types
import json
import numpy as np
import torch
from torch import nn
from .common import masked_mse, parameter_report
from ..history import sample_history_indices, validate_history_sampling
from ..peft_cache import TensorFeatureCache, freeze_all, tensor_key, frame_key, trainable_report, checkpoint_namespace

_CONFIG_HISTORY = object()


class UniNaVidXYZ(nn.Module):
    def __init__(self,native,tokenizer,normalizer,*,history_sampling=None,
                 peft_cached=False,feature_cache_dir=None,last_layers=4,feature_cache_disk=True):
        super().__init__()
        self.native,self.tokenizer,self.normalizer=native,tokenizer,normalizer
        self.history_sampling=validate_history_sampling(history_sampling)
        self.config=native.config  # native HF/DeepSpeed reads hidden_size for ZeRO bucket sizing
        vision=native.get_vision_tower()
        if not vision.is_loaded:vision.load_model()
        total=sum(p.numel() for p in native.parameters())
        decoder=sum(p.numel() for p in native.lm_head.parameters())
        old=native.lm_head
        native.lm_head=nn.Linear(native.config.hidden_size,75,device=old.weight.device,dtype=old.weight.dtype)
        # PanoUAV-E adaptation: lift only the upstream no_grad wrapper on this instance.
        forward=type(vision).forward
        if not hasattr(forward,'__wrapped__'):
            raise RuntimeError('Unexpected vision implementation; audit full-FT gradient path first')
        raw_forward=forward.__wrapped__
        self.peft_cached=bool(peft_cached)
        self.feature_cache=TensorFeatureCache(feature_cache_dir,enabled=peft_cached,disk=feature_cache_disk)
        self._eva_keys=None
        self._eva_key_offset=0
        def memory_bounded_forward(tower,images):
            # EVA is frozen in PEFT mode; cache its raw per-frame output.
            if isinstance(images,list):
                return [memory_bounded_forward(tower,x.unsqueeze(0)) for x in images]
            outputs=[]
            for chunk in images.split(4,dim=0):
                if not self.peft_cached:
                    from torch.utils.checkpoint import checkpoint
                    fn=lambda x:raw_forward(tower,x)
                    outputs.append(checkpoint(fn,chunk,use_reentrant=False) if torch.is_grad_enabled() else fn(chunk))
                    continue
                tower.eval()
                offset=self._eva_key_offset
                keys=(self._eva_keys[offset:offset+len(chunk)] if self._eva_keys is not None else
                      [tensor_key(frame,prefix='uninavid-eva') for frame in chunk])
                self._eva_key_offset+=len(chunk)
                cached=[self.feature_cache.get(key) for key in keys]
                missing=[i for i,value in enumerate(cached) if value is None]
                if missing:
                    with torch.no_grad():
                        fresh=raw_forward(tower,chunk[missing]).to(torch.bfloat16)
                    for local,index in enumerate(missing):
                        value=fresh[local:local+1].detach().cpu()
                        self.feature_cache.put(keys[index],{'features':value})
                        cached[index]={'features':value}
                outputs.append(torch.cat([value['features'].to(device=chunk.device,dtype=chunk.dtype) for value in cached],dim=0))
            return torch.cat(outputs,dim=0)
        vision.forward=types.MethodType(memory_bounded_forward,vision)
        if peft_cached:
            freeze_all(native)
            native.lm_head.requires_grad_(True)
            llama_layers=None
            for target in (getattr(native,'model',None),getattr(getattr(native,'model',None),'model',None)):
                if target is not None and hasattr(target,'layers'):
                    llama_layers=target.layers;break
            if llama_layers is None:
                raise RuntimeError('Could not locate Uni-NaVid Llama transformer layers for PEFT mode')
            if not 1<=last_layers<=len(llama_layers):raise ValueError('Invalid last_layers')
            for layer in llama_layers[-int(last_layers):]:layer.requires_grad_(True)
        else:
            native.requires_grad_(True)
        native.config.use_cache=False
        native.config.run_type='train'  # retain native video compression without an inter-sample online cache
        if peft_cached:native.gradient_checkpointing_disable()
        else:native.gradient_checkpointing_enable()
        vision.vision_tower.use_checkpoint=False  # entire visual microbatch is checkpointed above
        self.param_report=parameter_report(native,original_total=total,original_decoder=decoder,decoder=[native.lm_head])
        self.param_report.update(peft_cached=peft_cached,last_trainable_layers=int(last_layers) if peft_cached else None,
                                 feature_cache_dir=str(feature_cache_dir) if feature_cache_dir else None,
                                 **trainable_report(native))

    def forward(self,input_ids,attention_mask,images,prompts,actions=None,action_mask=None,image_keys=None):
        # Enforce the cap even for callers supplying preprocessed tensors.
        # Do this per sample before native concatenation computes image_counts.
        if torch.is_tensor(images) and images.ndim==4:
            images=[images]
        selected=[sample_history_indices(len(frames),self.history_sampling) for frames in images]
        self._eva_keys=([keys[i] for keys,indices in zip(image_keys,selected) for i in indices]
                        if image_keys is not None else None)
        self._eva_key_offset=0
        images=[frames[indices] for frames,indices in zip(images,selected)]
        # Dummy ignored labels let the native multimodal preparer align variable history lengths.
        labels=torch.full_like(input_ids,-100)
        ids,mask,cache,embeddings,_=self.native.prepare_inputs_labels_for_multimodal(
            input_ids,attention_mask,None,labels,images,prompts=prompts)
        output=self.native.model(input_ids=ids,attention_mask=mask,inputs_embeds=embeddings,
                                 past_key_values=cache,use_cache=False,return_dict=True)
        last=mask.long().sum(-1)-1
        hidden=output.last_hidden_state[torch.arange(len(last),device=last.device),last]
        prediction=self.native.lm_head(hidden).reshape(-1,25,3)
        result={'prediction':prediction}
        if actions is not None:result['loss']=masked_mse(prediction,actions,action_mask)
        return result

    def collate(self,samples):
        from uninavid.constants import IMAGE_TOKEN_INDEX
        from uninavid.mm_utils import tokenizer_image_token
        from uninavid.conversation import conv_templates
        ids=[];images=[];prompts=[];image_keys=[]
        for sample in samples:
            state=', '.join(f'{v:.3f}' for v in sample['state'])
            question=(f"[Navigation] {sample['language']} Current UAV body velocity XYZ in m/s: [{state}]. "
                      "Predict 25 future XYZ velocities with fixed yaw.")
            conv=conv_templates['vicuna_v1'].copy()
            conv.append_message(conv.roles[0],'<image>\n'+question)
            conv.append_message(conv.roles[1],None)
            token_ids=tokenizer_image_token(conv.get_prompt(),self.tokenizer,IMAGE_TOKEN_INDEX,return_tensors='pt')
            # Same visual markers and ordering as the official EVT agent.
            idx=(token_ids==IMAGE_TOKEN_INDEX).nonzero().flatten()
            if len(idx)!=1:raise ValueError('Exactly one image insertion site required')
            p=int(idx[0])
            special=lambda s:torch.tensor(self.tokenizer(s,add_special_tokens=False).input_ids,dtype=torch.long)
            token_ids=torch.cat([token_ids[:p],special('<video_special>'),special('<image_sep>'),token_ids[p:p+1],
                                 special('</video_special>'),special('<image_special>'),special('</image_special>'),
                                 special('[Navigation]'),token_ids[p+1:]])
            ids.append(token_ids);prompts.append([question])
            selected=sample_history_indices(len(sample['images']),self.history_sampling)
            processed=self.native.get_vision_tower().image_processor.preprocess(
                [sample['images'][i] for i in selected],do_resize=False,do_center_crop=False,return_tensors='pt')['pixel_values']
            images.append(processed)
            if self.peft_cached:
                image_keys.append([frame_key(sample,i,prefix='uninavid-eva-224-letterbox-v1') for i in selected])
        padded=nn.utils.rnn.pad_sequence(ids,batch_first=True,padding_value=self.tokenizer.pad_token_id or 0)
        mask=torch.arange(padded.shape[1])[None,:]<torch.tensor([len(i) for i in ids])[:,None]
        batch={'input_ids':padded,'attention_mask':mask,'images':images,'prompts':prompts}
        if self.peft_cached:batch['image_keys']=image_keys
        if all('actions' in s for s in samples):
            batch['actions']=torch.from_numpy(np.stack([self.normalizer.normalize(s['actions']) for s in samples]))
            batch['action_mask']=torch.from_numpy(np.stack([s['action_mask'] for s in samples]))
        return batch

    def predict(self,observations):
        batch=self.collate(observations)
        device=next(self.parameters()).device;dtype=next(self.parameters()).dtype
        batch={k:([x.to(device=device,dtype=dtype) for x in v] if k=='images' else v.to(device) if torch.is_tensor(v) else v) for k,v in batch.items()}
        with torch.no_grad():prediction=self(**batch)['prediction'].float().cpu().numpy()
        return self.normalizer.denormalize(prediction)


def load(root,*,device='cuda',dtype=torch.bfloat16,history_sampling=_CONFIG_HISTORY,
         peft_cached=False,feature_cache_dir=None,last_layers=4,feature_cache_disk=True):
    root=Path(root)
    if peft_cached and feature_cache_dir:
        feature_cache_dir=Path(feature_cache_dir)/checkpoint_namespace(root,'checkpoints_pretrained/01_vla/uninavid','eva')
    sys.path.insert(0,str(root/'model/01_vla/uninavid'))
    from transformers import AutoTokenizer
    from uninavid.model.language_model.llava_llama_vid import LlavaLlamaAttForCausalLM
    from panouav_e.normalization import ActionNormalizer
    if history_sampling is _CONFIG_HISTORY:
        from panouav_e.runtime import config_for
        history_sampling=config_for('uninavid')['observation'].get('history_sampling')
    checkpoint=root/'checkpoints_pretrained/01_vla/uninavid/uninavid-7b-local'
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,use_fast=False,local_files_only=True)
    native,info=LlavaLlamaAttForCausalLM.from_pretrained(checkpoint,torch_dtype=dtype,low_cpu_mem_usage=True,
                                                       local_files_only=True,output_loading_info=True)
    if info['missing_keys'] or any(not k.startswith('model.vision_tower.') for k in info['unexpected_keys']):
        raise RuntimeError(f'Unexpected backbone loading mismatch: {info}')
    # The official lazy vision loader otherwise drops vision tensors embedded in the VLM shards.
    # Load those exact pretrained tensors after materializing the native EVA module.
    vision=native.get_vision_tower()
    if not vision.is_loaded:vision.load_model()
    index=json.loads((checkpoint/'pytorch_model.bin.index.json').read_text())['weight_map']
    prefix='model.vision_tower.'
    weights={}
    for shard in sorted({v for k,v in index.items() if k.startswith(prefix)}):
        tensors=torch.load(checkpoint/shard,map_location='cpu',weights_only=True,mmap=True)
        weights.update({k[len(prefix):]:v for k,v in tensors.items() if k.startswith(prefix)})
    vision.load_state_dict(weights,strict=True)
    del weights,tensors
    model=UniNaVidXYZ(native,tokenizer,ActionNormalizer(root/'data/panouav_e/normalization.json','zscore'),
                     history_sampling=history_sampling,peft_cached=peft_cached,
                     feature_cache_dir=feature_cache_dir,last_layers=last_layers,feature_cache_disk=feature_cache_disk)
    return model.to(device=device,dtype=dtype)
