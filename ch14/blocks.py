"""
Transformer Attention Blocks
"""

from collections import OrderedDict
import torch
from torch import nn
import einops

from rotary_embedding_torch import RotaryEmbedding
class MultiHeadAttention(torch.nn.Module):
    def __init__(self, d_model, attention_head_num):
        super(MultiHeadAttention, self).__init__()
        self.attention_head_num = attention_head_num
        self.d_model = d_model

        assert d_model % attention_head_num == 0
        self.scale = d_model ** -0.5
        self.softcap_value = 50.
        self.per_head_dmodel = d_model // attention_head_num

        self.qkv_layer = torch.nn.Linear(d_model, 3 * d_model)
        self.out_layer = torch.nn.Linear(d_model, d_model)

        self.rotary_emb = RotaryEmbedding(dim = self.per_head_dmodel)

        "----------------------------------"
        self.q_scale = torch.nn.Parameter(torch.ones(self.per_head_dmodel))
        self.k_scale = torch.nn.Parameter(torch.ones(self.per_head_dmodel))

    def forward(self, embedding,past_length = 1024):
        b,l,d = embedding.shape

        qky_x = self.qkv_layer(embedding)
        q, k, v = torch.split(qky_x, split_size_or_sections=self.d_model, dim=-1)
        q = einops.rearrange(q, "b s (h d) -> b h s d", h=self.attention_head_num)
        k = einops.rearrange(k, "b s (h d) -> b h s d", h=self.attention_head_num)
        v = einops.rearrange(v, "b s (h d) -> b h s d", h=self.attention_head_num)

        q = torch.nn.functional.normalize(q, dim = -1) * self.q_scale * self.scale
        k = torch.nn.functional.normalize(k, dim = -1) * self.k_scale * self.scale

        q = self.rotary_emb.rotate_queries_or_keys(q)
        k = self.rotary_emb.rotate_queries_or_keys(k)

        sim = einops.einsum(q, k, 'b h i d, b h j d -> b h i j')

        i, j = sim.shape[-2:]

        #causal_mask = torch.ones((i, j), dtype=torch.bool).triu(past_length).to(embedding.device)
        #causal_mask = torch.ones((i, j), device=embedding.device, dtype=torch.bool).triu(image_l + 1)

        #sim = sim.masked_fill(causal_mask, -torch.finfo(sim.dtype).max)
        attn = sim.softmax(dim=-1)
        out = einops.einsum(attn, v, 'b h i j, b h j d -> b h i d')
        embedding = einops.rearrange(out, "b h s d -> b s (h d)")
        embedding = self.out_layer(embedding)
        embedding = embedding[:,-l:]
        return embedding


from st_moe_pytorch import MoE,SparseMoEBlock
class ResidualAttention(nn.Module):
    """
    Residual Attention Block
    """

    def __init__(self,d_model,attention_head_num):

        super().__init__()
        self.attention_head_num = attention_head_num
        self.merge_norm = torch.nn.RMSNorm(d_model)
        self.attn = MultiHeadAttention(d_model, attention_head_num)  # self attention
        self.mlp = torch.nn.Sequential(torch.nn.GLU(),torch.nn.Linear((d_model // 2), d_model, bias=False))  # 注意这里输入的维度不要乘2

    def forward(self,x: torch.Tensor):
        residual = x

        x = self.merge_norm(x)
        attn_output = self.attn(x)
        x = residual + self.mlp(attn_output)  # norm and apply residual FFN
        return x

