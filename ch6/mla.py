import torch
import einops
from rotary_embedding_torch import RotaryEmbedding

# 定义一个基于Multi-head Attention并使用MLA（Multi-head Latent Attention）机制的类
class MultiHeadAttention_MLA(torch.nn.Module):
    def __init__(self, d_model, attention_head_num):
        super(MultiHeadAttention_MLA, self).__init__()
        self.attention_head_num = attention_head_num  # 注意力头的数量
        self.d_model = d_model  # 模型的维度

        # 确保d_model可以被attention_head_num整除
        assert d_model % attention_head_num == 0
        self.scale = d_model ** -0.5  # 缩放因子，用于缩放注意力分数
        self.softcap_value = 50.  # 一个软限制值，但在此代码中未看到其具体使用
        self.per_head_dmodel = d_model // attention_head_num  # 每个注意力头的维度

        # 定义Q的线性变换和归一化层
        self.q_rope_dense = torch.nn.Linear(self.per_head_dmodel, self.per_head_dmodel * 2)
        self.q_norm = torch.nn.RMSNorm(self.per_head_dmodel * 2)

        # 定义Q和K在低秩空间中的维度
        self.qk_nope_dim = self.per_head_dmodel
        self.qk_rope_dim = self.per_head_dmodel

        # 定义K和V的投影维度及其相关层
        self.kv_proj_dim = self.d_model
        self.kv_proj_dim_VS_qk_rope_dim = (self.kv_proj_dim + self.qk_rope_dim)
        self.kv_layernorm = torch.nn.RMSNorm(self.kv_proj_dim)
        self.kv_dense = torch.nn.Linear(self.kv_proj_dim, (self.d_model + self.attention_head_num * self.qk_nope_dim))

        # 定义一个线性层，用于生成Q, K, V的初始表示
        self.qkv_layer = torch.nn.Linear(d_model, (d_model + self.kv_proj_dim_VS_qk_rope_dim))

        # 定义旋转嵌入，用于Q和K的旋转操作
        self.rotary_embedding = RotaryEmbedding(self.per_head_dmodel // 2)

        # 定义输出层
        self.out_layer = torch.nn.Linear(d_model, d_model)

    def forward(self, embedding, past_length=0):
        # 获取输入embedding的形状
        B, S, D = embedding.shape

        # 通过线性层生成Q, K, V的初始表示
        qky_x = self.qkv_layer(embedding)

        # 分割Q和压缩的KV
        q, compressed_kv = torch.split(qky_x, split_size_or_sections=[self.d_model, self.kv_proj_dim_VS_qk_rope_dim],
                                       dim=-1)

        # 对Q进行重排、线性变换和归一化
        q = einops.rearrange(q, "b s (h d) -> b h s d", h=self.attention_head_num)
        q = self.q_norm(self.q_rope_dense(q))

        # 分割Q为两部分，并对其中一部分应用旋转嵌入
        q, q_for_rope = torch.split(q, [self.qk_nope_dim, self.qk_rope_dim], dim=-1)
        q_for_rope = self.rotary_embedding.rotate_queries_or_keys(q_for_rope)

        # 分割压缩的KV，并对K部分进行归一化和线性变换
        KV_for_lora, K_for_rope = torch.split(compressed_kv, [self.kv_proj_dim, self.qk_rope_dim], dim=-1)
        KV_for_lora = self.kv_layernorm(KV_for_lora)
        KV = self.kv_dense(KV_for_lora)
        KV = einops.rearrange(KV, "b s (h d) -> b h s d", h=self.attention_head_num)
        K, V = torch.split(KV, [self.qk_nope_dim, self.per_head_dmodel], dim=-1)

        # 扩展K_for_rope以匹配注意力头的数量
        K_for_rope = einops.repeat(K_for_rope, "b s d -> b h s d", h=self.attention_head_num)

        # 合并Q和K的头部，准备进行注意力计算
        q_heads = torch.cat([q, q_for_rope], dim=-1)
        k_heads = torch.cat([K, K_for_rope], dim=-1)
        v_heads = V  # V已经之前被重排过了

        # 缩放Q并计算注意力分数
        q_heads = q_heads * self.scale
        sim = einops.einsum(q_heads, k_heads, 'b h i d, b h j d -> b h i j')

        # 应用因果掩码，并计算softmax注意力权重
        mask_value = -torch.finfo(sim.dtype).max
        i, j = sim.shape[-2:]
        causal_mask = torch.ones((i, j), dtype=torch.bool).triu(past_length).to(embedding.device)
        sim = sim.masked_fill(causal_mask, mask_value)
        attn = sim.softmax(dim=-1)

        # 使用注意力权重对V进行加权，并得到输出embedding
        out = einops.einsum(attn, v_heads, 'b h i j, b h j d -> b h i d')
        embedding = einops.rearrange(out, "b h s d -> b s (h d)")
        embedding = self.out_layer(embedding)

        return embedding



