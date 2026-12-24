
from typing import Optional, Tuple, Union
from torch import Tensor
import torch, math, einops

def modulate(x, shift, scale):
    return x * (1 + scale) + shift

class MLP(torch.nn.Module):
    """MLP.

    MLP will take the input with h hidden state, project it to 4*h
    hidden dimension, perform nonlinear transformation, and project the
    state back into h hidden dimension.
    """

    def __init__(self, hidden_size=384, add_bias_linear=False):
        super(MLP, self).__init__()

        self.add_bias = add_bias_linear
        self.hidden_size = hidden_size
        # Project to 4h. If using swiglu double the output width, see https://arxiv.org/pdf/2002.05202.pdf
        self.dense_h_to_4h = torch.nn.Linear(
            hidden_size,
            hidden_size * 4,
            bias=self.add_bias
        )

        def swiglu(x):
            x = torch.chunk(x, 2, dim=-1)
            return torch.nn.functional.silu(x[0]) * x[1]

        self.activation_func = swiglu

        # Project back to h.
        self.dense_4h_to_h = torch.nn.Linear(
            hidden_size * 2,
            hidden_size,
            bias=self.add_bias
        )

    def forward(self, hidden_states):
        # [s, b, 4hp]
        intermediate_parallel = self.dense_h_to_4h(hidden_states)
        intermediate_parallel = self.activation_func(intermediate_parallel)
        # [s, b, h]
        output = self.dense_4h_to_h(intermediate_parallel)
        return output


def softclamp(t, value=50.):
    """
    这个函数实现了一种“软夹持”操作。它首先将输入张量 t 除以一个给定的值（默认为 50.），
    然后应用 tanh 函数，最后再乘以相同的值。tanh 函数将输入映射到 [-1, 1] 的范围内，
    而通过这种变换，原始输入的范围被“软”限制在了一个由 value 参数控制的范围内。
    这种操作可以在需要限制数据范围但不希望引入硬截断的情况下使用。
    """
    return (t / value).tanh() * value


# 检查变量v是否存在（即不是None）
def exists(v):
    return v is not None

from torch.nn.init import constant_, xavier_normal_, xavier_uniform_
from torch.nn.parameter import Parameter
from rotary_embedding_torch import RotaryEmbedding

class MultiHeadAttention_GQA(torch.nn.Module):
    def __init__(self,
        d_model, attention_head_num,    #这里在论文里面就是query_heads
        kv_heads = 3,   #这里多了一个kv_heads
        layer_norm: bool = True,
        layer_norm_eps: float = 1e-5,
        gamma_init: float = 1.0):
        super(MultiHeadAttention_GQA, self).__init__()
        self.attention_head_num = attention_head_num
        self.d_model = d_model

        self.query_heads = query_heads = attention_head_num
        self.kv_heads = kv_heads
        self.layer_norm = layer_norm
        self.layer_norm_eps = layer_norm_eps
        self.gamma_init = gamma_init

        if self.query_heads % self.kv_heads != 0:
            raise ValueError(f"query_heads ({query_heads}) must be divisible by kv_heads ({kv_heads})")
        elif (d_model % self.query_heads != 0) or (d_model % self.kv_heads != 0):
            raise ValueError(f"embed_dim ({d_model}) must be divisible by query_heads ({query_heads}) and kv_heads ({kv_heads})")

        assert d_model % attention_head_num == 0
        self.scale = d_model ** -0.5
        self.softcap_value = 50.
        self.per_head_dmodel = head_dim = d_model // attention_head_num

        self.qkv_layer = torch.nn.Linear(d_model, 3 * d_model)
        self.rotary_embedding = RotaryEmbedding(self.per_head_dmodel // (2 * kv_heads), use_xpos=True)
        self.out_layer = torch.nn.Linear(d_model, d_model)

        "-----------------以上是基本attention计算，下面是GQA内容--------------------"
        self.kv_embed_dim = kv_embed_dim = d_model // query_heads * kv_heads
        self.k_proj = torch.nn.Linear(d_model, kv_embed_dim)
        self.v_proj = torch.nn.Linear(d_model, kv_embed_dim)
        self.num_head_groups = query_heads//kv_heads    #这里再次的分组

    def forward(self, embedding, past_length = 1024):
        qky_x = self.qkv_layer(embedding)

        q, k, v = torch.split(qky_x, split_size_or_sections=self.d_model, dim=-1)
        k = self.k_proj(k);v = self.v_proj(v)

        q = einops.rearrange(q, "b s (h d) -> b h s d", h=self.attention_head_num)
        k = einops.rearrange(k, "b s (h d) -> b h s d", h=self.kv_heads)
        v = einops.rearrange(v, "b s (h d) -> b h s d", h=self.kv_heads)

        q, k = self.rotary_embedding.rotate_queries_and_keys(q, k, seq_dim=2)

        q = q * self.scale
        q = einops.rearrange(q, "b (h g) n d -> b g h n d", g=self.num_head_groups)
        sim = einops.einsum(q, k, 'b g h i d, b h j d -> b g h i j')

        mask_value = -torch.finfo(sim.dtype).max
        i, j = sim.shape[-2:]
        causal_mask = torch.ones((i, j), dtype=torch.bool).triu(past_length).to(embedding.device)
        sim = sim.masked_fill(causal_mask, mask_value)
        attn = sim.softmax(dim=-1)
        out = einops.einsum(attn, v, 'b g h i j, b h j d -> b g h i d')
        embedding = einops.rearrange(out, "b g h n d -> b n (h g d)")
        embedding = self.out_layer(embedding)

        return embedding



if __name__ == '__main__':
    embedding = torch.randn(size=(2,48,384))
    atten = MultiHeadAttention_GQA(384,attention_head_num=6)
    atten(embedding)
