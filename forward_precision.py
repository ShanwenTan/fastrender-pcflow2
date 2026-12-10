"""BF16 rotary embeddings and fused attention for Wan TI2V."""

from types import MethodType

from diffsynth.models.wan_video_dit import set_to_torch_norm
from diffsynth.models.wan_video_vae import Upsample
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


class WanSDPAttention(nn.Module):
    """Prefer CUDA FlashAttention and fall back to memory-efficient SDPA."""

    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads

    def forward(self, q, k, v):
        q, k, v = (x.unflatten(-1, (self.num_heads, -1)).transpose(1, 2) for x in (q, k, v))
        if q.is_cuda:
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION], set_priority=True):
                output = F.scaled_dot_product_attention(q, k, v)
        else:
            output = F.scaled_dot_product_attention(q, k, v)
        return output.transpose(1, 2).flatten(2)


def rotary_embedding(x, freqs, num_heads):
    real, imag = x.reshape(*x.shape[:2], num_heads, -1, 2).unbind(-1)
    cosine, sine = freqs.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((real * cosine - imag * sine, imag * cosine + real * sine), dim=-1).flatten(2)


def wan_self_attention(self, x, freqs):
    q = rotary_embedding(self.norm_q(self.q(x)), freqs, self.num_heads)
    k = rotary_embedding(self.norm_k(self.k(x)), freqs, self.num_heads)
    return self.o(self.attn(q, k, self.v(x)))


def configure_wan_bf16(dit):
    # Use the same position frequencies as Wan without promoting full q/k
    # activations to complex128 for every block.
    dit.freqs = tuple(torch.view_as_real(table).flatten(-2).to(torch.bfloat16) for table in dit.freqs)
    set_to_torch_norm([dit])
    for block in dit.blocks:
        for attention in (block.self_attn, block.cross_attn):
            attention.attn = WanSDPAttention(attention.num_heads)
        block.self_attn.forward = MethodType(wan_self_attention, block.self_attn)


def configure_vae_bf16(vae):
    # PyTorch 2.10 supports the BF16 nearest-exact operation directly.
    for layer in vae.modules():
        if isinstance(layer, Upsample):
            layer.forward = MethodType(nn.Upsample.forward, layer)
