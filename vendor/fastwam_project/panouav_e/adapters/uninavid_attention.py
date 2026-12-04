"""Fused attention for the unchanged Uni-NaVid Llama and EVA architectures."""
import types
import torch
from torch.nn import functional as F


def eva_sdpa_forward(self, x, rel_pos_bias=None):
    batch, length, _ = x.shape
    bias = None
    if self.q_bias is not None:
        bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias), self.v_bias))
    qkv = F.linear(x, self.qkv.weight, bias)
    q, k, v = qkv.reshape(batch, length, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
    mask = rel_pos_bias
    if self.relative_position_bias_table is not None:
        count = self.window_size[0] * self.window_size[1] + 1
        relative = self.relative_position_bias_table[self.relative_position_index.reshape(-1)]
        relative = relative.reshape(count, count, -1).permute(2, 0, 1).unsqueeze(0)
        mask = relative if mask is None else relative + mask
    if mask is not None:
        mask = mask.to(dtype=q.dtype, device=q.device)
    output = F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, scale=self.scale,
        dropout_p=self.attn_drop.p if self.training else 0.)
    return self.proj_drop(self.proj(output.transpose(1, 2).reshape(batch, length, -1)))


def enable_eva_sdpa(vision):
    from uninavid.model.multimodal_encoder.eva_vit import Attention
    count = 0
    for module in vision.modules():
        if isinstance(module, Attention):
            module.forward = types.MethodType(eva_sdpa_forward, module)
            count += 1
    if not count:
        raise ValueError('Expected the native EVA attention modules')
    return count


def enable_native_llama_flash_attention():
    # Exactly the upstream training entry point's patch; training and XYZ
    # prediction use full sequences with use_cache=False.
    from uninavid.train import llama_flash_attn_monkey_patch as native
    from flash_attn.bert_padding import unpad_input
    def unpad_compatible(states, mask):
        result = unpad_input(states, mask)
        if len(result) not in (4, 5):
            raise RuntimeError('Unsupported FlashAttention padding interface')
        # Recent flash-attn also returns used lengths for unused-mask support.
        # Native Uni-NaVid passes only a validity mask, so the first four agree.
        return result[:4]
    native.unpad_input = unpad_compatible
    native.replace_llama_attn_with_flash_attn(inference=False)
