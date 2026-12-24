from torch import Tensor
import torch, math, einops
#我没必要去研究flashattention
def softclamp(t, value=50.):
    """
    这个函数实现了一种“软夹持”操作。它首先将输入张量 t 除以一个给定的值（默认为 50.），
    然后应用 tanh 函数，最后再乘以相同的值。tanh 函数将输入映射到 [-1, 1] 的范围内，
    而通过这种变换，原始输入的范围被“软”限制在了一个由 value 参数控制的范围内。
    这种操作可以在需要限制数据范围但不希望引入硬截断的情况下使用。
    """
    return (t / value).tanh() * value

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

    def forward(self, embedding, past_length=0):
        qky_x = self.qkv_layer(embedding)

        q, k, v = torch.split(qky_x, split_size_or_sections=self.d_model, dim=-1)
        q = einops.rearrange(q, "b s (h d) -> b h s d", h=self.attention_head_num)
        k = einops.rearrange(k, "b s (h d) -> b h s d", h=self.attention_head_num)
        v = einops.rearrange(v, "b s (h d) -> b h s d", h=self.attention_head_num)

        q = q * self.scale
        sim = einops.einsum(q, k, 'b h i d, b h j d -> b h i j')
        sim = softclamp(sim, self.softcap_value)

        mask_value = -torch.finfo(sim.dtype).max

        i, j = sim.shape[-2:]
        causal_mask = torch.ones((i, j), dtype=torch.bool).triu(past_length).to(embedding.device)
        sim = sim.masked_fill(causal_mask, mask_value)

        attn = sim.softmax(dim=-1)
        out = einops.einsum(attn, v, 'b h i j, b h j d -> b h i d')
        embedding = einops.rearrange(out, "b h s d -> b s (h d)")
        embedding = self.out_layer(embedding)

        return embedding


from rotary_embedding_torch import RotaryEmbedding
class MultiHeadAttention_MHA(torch.nn.Module):
    def __init__(self, d_model, attention_head_num):
        super(MultiHeadAttention_MHA, self).__init__()
        self.attention_head_num = attention_head_num
        self.d_model = d_model

        assert d_model % attention_head_num == 0
        self.scale = d_model ** -0.5
        self.softcap_value = 50.
        self.per_head_dmodel = d_model // attention_head_num

        self.qkv_layer = torch.nn.Linear(d_model, 3 * d_model)
        self.rotary_embedding = RotaryEmbedding(self.per_head_dmodel // 2, use_xpos=True)

        self.out_layer = torch.nn.Linear(d_model, d_model)

    def forward(self, embedding, past_length = 0):
        qky_x = self.qkv_layer(embedding)

        q, k, v = torch.split(qky_x, split_size_or_sections=self.d_model, dim=-1)
        q = einops.rearrange(q, "b s (h d) -> b h s d", h=self.attention_head_num)
        k = einops.rearrange(k, "b s (h d) -> b h s d", h=self.attention_head_num)
        v = einops.rearrange(v, "b s (h d) -> b h s d", h=self.attention_head_num)

        q, k = self.rotary_embedding.rotate_queries_and_keys(q, k, seq_dim=2)


        q = q * self.scale
        sim = einops.einsum(q, k, 'b h i d, b h j d -> b h i j')

        #sim = softclamp(sim, self.softcap_value)

        mask_value = -torch.finfo(sim.dtype).max

        i, j = sim.shape[-2:]
        causal_mask = torch.ones((i, j), dtype=torch.bool).triu(past_length).to(embedding.device)
        sim = sim.masked_fill(causal_mask, mask_value)

        attn = sim.softmax(dim=-1)
        out = einops.einsum(attn, v, 'b h i j, b h j d -> b h i d')
        embedding = einops.rearrange(out, "b h s d -> b s (h d)")
        embedding = self.out_layer(embedding)

        return embedding

class MultiHeadAttention_MQA(torch.nn.Module):
    def __init__(self, d_model, attention_head_num):
        super(MultiHeadAttention_MQA, self).__init__()
        self.attention_head_num = attention_head_num
        self.d_model = d_model

        assert d_model % attention_head_num == 0
        self.scale = d_model ** -0.5
        self.softcap_value = 50.
        self.per_head_dmodel = d_model // attention_head_num

        #这里的核心是在这里，把K和V的最后一个维度变少，这样在生成的时候，本身只需要一个head，然后再用expand重叠了多个head
        self.qkv_layer = torch.nn.Linear(d_model, (d_model + 2 * self.per_head_dmodel))
        self.rotary_embedding = RotaryEmbedding(self.per_head_dmodel // 2, use_xpos=True)

        self.out_layer = torch.nn.Linear(d_model, d_model)

    def forward(self, embedding, past_length = 0):
        B,S,D = embedding.shape
        qky_x = self.qkv_layer(embedding)

        q, k, v = torch.split(qky_x, split_size_or_sections=[self.d_model,self.per_head_dmodel,self.per_head_dmodel], dim=-1)
        #print(q.shape,k.shape,v.shape)  #   torch.Size([360, 48, 384]) torch.Size([360, 48, 64]) torch.Size([360, 48, 64])
        q = einops.rearrange(q, "b s (h d) -> b h s d", h=self.attention_head_num)
        k = k.unsqueeze(2).expand(B, -1, self.attention_head_num, -1).transpose(1,2)
        v = v.unsqueeze(2).expand(B, -1, self.attention_head_num, -1).transpose(1,2)

        q, k = self.rotary_embedding.rotate_queries_and_keys(q, k, seq_dim=2)

        q = q * self.scale
        sim = einops.einsum(q, k, 'b h i d, b h j d -> b h i j')

        #sim = softclamp(sim, self.softcap_value)

        mask_value = -torch.finfo(sim.dtype).max

        i, j = sim.shape[-2:]
        causal_mask = torch.ones((i, j), dtype=torch.bool).triu(past_length).to(embedding.device)
        sim = sim.masked_fill(causal_mask, mask_value)

        attn = sim.softmax(dim=-1)
        out = einops.einsum(attn, v, 'b h i j, b h j d -> b h i d')
        embedding = einops.rearrange(out, "b h s d -> b s (h d)")
        embedding = self.out_layer(embedding)

        return embedding

class MultiHeadAttention_MLA(torch.nn.Module):
    def __init__(self, d_model, attention_head_num):
        super(MultiHeadAttention_MLA, self).__init__()
        self.attention_head_num = attention_head_num
        self.d_model = d_model

        assert d_model % attention_head_num == 0
        self.scale = d_model ** -0.5
        self.softcap_value = 50.
        self.per_head_dmodel = d_model // attention_head_num

        self.q_rope_dense = torch.nn.Linear(self.per_head_dmodel, self.per_head_dmodel * 2)
        self.q_norm = torch.nn.RMSNorm(self.per_head_dmodel * 2)
        self.qk_nope_dim = self.per_head_dmodel
        self.qk_rope_dim = self.per_head_dmodel

        self.kv_proj_dim = self.d_model
        self.kv_proj_dim_VS_qk_rope_dim = (self.kv_proj_dim + self.qk_rope_dim)
        self.kv_layernorm = torch.nn.RMSNorm(self.kv_proj_dim)
        self.kv_dense = torch.nn.Linear(self.kv_proj_dim, (self.d_model + self.attention_head_num * self.qk_nope_dim))

        # 这里的核心是在这里，把K和V的最后一个维度变少，这样在生成的时候，本身只需要一个head，然后再用expand重叠了多个head
        self.qkv_layer = torch.nn.Linear(d_model, (d_model + self.kv_proj_dim_VS_qk_rope_dim))

        self.rotary_embedding = RotaryEmbedding(self.per_head_dmodel // 2)

        self.out_layer = torch.nn.Linear(d_model, d_model)

    def forward(self, embedding, past_length=0):
        #assert kv_cache != None, raiseExceptions("kv_cache has not been set")

        B, S, D = embedding.shape
        qky_x = self.qkv_layer(embedding)

        q, compressed_kv = torch.split(qky_x, split_size_or_sections=[self.d_model, self.kv_proj_dim_VS_qk_rope_dim],
                                       dim=-1)

        # print(q.shape,k.shape,v.shape)  #   torch.Size([360, 48, 384]) torch.Size([360, 48, 64]) torch.Size([360, 48, 64])
        q = einops.rearrange(q, "b s (h d) -> b h s d", h=self.attention_head_num)
        q = self.q_norm(self.q_rope_dense(q))

        # torch.Size([2, 6, 48, 64])  , torch.Size([2, 6, 48, 64])
        q, q_for_rope = torch.split(q, [self.qk_nope_dim, self.qk_rope_dim], dim=-1)
        q_for_rope = self.rotary_embedding.rotate_queries_or_keys(q_for_rope)  # torch.Size([2, 6, 48, 64])

        KV_for_lora, K_for_rope = torch.split(compressed_kv, [self.kv_proj_dim, self.qk_rope_dim], dim=-1)
        KV_for_lora = self.kv_layernorm(KV_for_lora)

        KV = self.kv_dense(KV_for_lora)
        KV = einops.rearrange(KV, "b s (h d) -> b h s d", h=self.attention_head_num)
        K, V = torch.split(KV, [self.qk_nope_dim, self.per_head_dmodel], dim=-1)
        K_for_rope = einops.repeat(K_for_rope, "b s d -> b h s d", h=self.attention_head_num)

        # split into multiple heads
        q_heads = torch.cat([q, q_for_rope], dim=-1)
        k_heads = torch.cat([K, K_for_rope], dim=-1)
        v_heads = V  # already reshaped before the split

        q_heads = q_heads * self.scale
        sim = einops.einsum(q_heads, k_heads, 'b h i d, b h j d -> b h i j')

        mask_value = -torch.finfo(sim.dtype).max

        i, j = sim.shape[-2:]
        causal_mask = torch.ones((i, j), dtype=torch.bool).triu(past_length).to(embedding.device)
        sim = sim.masked_fill(causal_mask, mask_value)

        attn = sim.softmax(dim=-1)
        out = einops.einsum(attn, v_heads, 'b h i j, b h j d -> b h i d')
        embedding = einops.rearrange(out, "b h s d -> b s (h d)")
        embedding = self.out_layer(embedding)

        return embedding

class MultiHeadAttention_MGQA(torch.nn.Module):
    """
        多头注意力机制的MGQA实现版本，用于处理序列数据中的自注意力。

        参数:
        - embed_dim: 嵌入向量的维度。
        - query_heads: 查询头的数量。
        - kv_heads: 键值头的数量，默认为2。
        - dropout: dropout概率，默认为0.0。
        - bias: 是否在线性层中使用偏置项，默认为True。
        - layer_norm: 是否使用层归一化，默认为True。
        - layer_norm_eps: 层归一化时的epsilon值，默认为1e-5。
        - gamma_init: 初始化时的增益值，默认为1.0。
        - device: 指定设备，默认为None。
        - dtype: 指定数据类型，默认为None。
    """

    def __init__(self, d_model: int, attention_head_num: int, kv_heads: int = 2,
                     dropout: float = 0.0, bias: bool = True, layer_norm: bool = True,
                     layer_norm_eps: float = 1e-5, gamma_init: float = 1.0, device=None, dtype=None):
            super().__init__()
            self.embed_dim = embed_dim = d_model
            self.query_heads = query_heads = attention_head_num

            # 确保query_heads可以被kv_heads整除
            assert query_heads % kv_heads == 0, print("query_heads % kv_heads must be 0")
            self.kv_heads = kv_heads
            self.dropout = dropout
            self.layer_norm = layer_norm
            self.gamma_init = gamma_init

            # 检查embed_dim是否可以被query_heads和kv_heads整除
            if self.query_heads % self.kv_heads != 0:
                raise ValueError(
                    f"query_heads ({query_heads}) must be divisible by "
                    f"kv_heads ({kv_heads})"
                )
            elif (embed_dim % self.query_heads != 0) or (embed_dim % self.kv_heads != 0):
                raise ValueError(
                    f"embed_dim ({embed_dim}) must be divisible by "
                    f"query_heads ({query_heads}) and kv_heads ({kv_heads})"
                )

            # 计算每个头的维度
            head_dim = embed_dim // query_heads
            # 确保head_dim可以被8整除且不超过128
            if not head_dim % 8 == 0:
                raise ValueError(
                    f"head_dim (embed_dim / num_heads = {head_dim}) must be divisible by 8"
                )
            if not head_dim <= 128:
                raise ValueError(
                    f"head_dim (embed_dim / num_heads = {head_dim}) must be <= 128"
                )

            # 查询、键值投影层
            self.q_proj = torch.nn.Linear(embed_dim, embed_dim, bias=bias, device=device, dtype=dtype)
            kv_embed_dim = embed_dim // query_heads * kv_heads
            self.k_proj = torch.nn.Linear(embed_dim, kv_embed_dim, bias=bias, device=device, dtype=dtype)
            self.v_proj = torch.nn.Linear(embed_dim, kv_embed_dim, bias=bias, device=device, dtype=dtype)

            # 层归一化
            self.norm = None
            if layer_norm:
                self.norm = torch.nn.RMSNorm(embed_dim, eps=layer_norm_eps, device=device, dtype=dtype)

            # 输出投影层
            self.out_proj = torch.nn.Linear(embed_dim, embed_dim, bias=bias, device=device, dtype=dtype)

            self.d_model = embed_dim
            self.mga_dim = embed_dim // 3
            self.qkv_layer = torch.nn.Linear(embed_dim, (embed_dim + self.mga_dim + self.mga_dim))
            self.per_head_dmodel = embed_dim // query_heads
            self.rotary_embedding = RotaryEmbedding(self.per_head_dmodel // 2, use_xpos=True)

            self._reset_parameters()

    def _reset_parameters(self):
            # 初始化查询投影层权重
            torch.nn.init.xavier_normal_(self.q_proj.weight)
            if self.q_proj.bias is not None:
                torch.nn.init.constant_(self.q_proj.bias, 0)
            # 初始化键值投影层权重
            torch.nn.init.xavier_normal_(self.k_proj.weight)
            if self.k_proj.bias is not None:
                torch.nn.init.constant_(self.k_proj.bias, 0)

            # 根据MAGNETO的初始化策略初始化键值投影层和输出投影层权重
            torch.nn.init.xavier_normal_(self.v_proj.weight, gain=self.gamma_init)
            if self.v_proj.bias is not None:
                torch.nn.init.constant_(self.v_proj.bias, 0)
            torch.nn.init.xavier_normal_(self.out_proj.weight, gain=self.gamma_init)
            if self.out_proj.bias is not None:
                torch.nn.init.constant_(self.out_proj.bias, 0)

    def forward(self, embedding, past_length=0, need_weights: bool = False, is_causal: bool = False,
                    average_attn_weights: bool = False):
            # 输入形状：(b, n, d)
            B, S, D = embedding.shape
            # 通过qkv_layer获取查询、键值和额外的MGA维度
            qky_x = self.qkv_layer(embedding)
            q, k, v = torch.split(qky_x, split_size_or_sections=[self.d_model, self.mga_dim, self.mga_dim], dim=-1)

            # 将'd'维度展开成'h'个独立的注意力头
            q = einops.rearrange(q, "b n (h d) -> b n h d", h=self.query_heads)
            k = einops.rearrange(k, "b n (h d) -> b n h d", h=self.kv_heads)
            v = einops.rearrange(v, "b n (h d) -> b n h d", h=self.kv_heads)

            # 应用注意力机制，然后将'h'个注意力头重新折叠回'd'
            x, attn = self.scaled_dot_product_gqa(
                query=q,
                key=k,
                value=v,
                past_length=past_length,
                is_causal=is_causal,
                need_weights=need_weights,
                average_attn_weights=average_attn_weights,
                force_grouped=False,
            )
            x = einops.rearrange(x, "b n h d -> b n (h d)")

            # 根据MAGNETO架构，在线性输出投影之前应用额外的层归一化
            if self.layer_norm:
                assert self.norm is not None
                x = self.norm(x)
            # 线性投影注意力输出
            x = self.out_proj(x)

            return x

    def scaled_dot_product_gqa(
            self, query: Tensor, key: Tensor,
            value: Tensor, dropout: float = 0.0, past_length=0,
            scale = None, mask = None, is_causal = None,
            need_weights: bool = False, average_attn_weights: bool = False, force_grouped: bool = False,
    ):

        if (mask is not None) and (is_causal is not None):
            raise ValueError(
                "Only one of 'mask' and 'is_causal' should be provided, but got both."
            )
        elif not query.ndim == key.ndim == value.ndim == 4:
            raise ValueError(
                f"Expected query, key, and value to be 4-dimensional, but got shapes "
                f"{query.shape}, {key.shape}, and {value.shape}."
            )

        query = einops.rearrange(query, "b n h d -> b h n d")
        key = einops.rearrange(key, "b s h d -> b h s d")
        value = einops.rearrange(value, "b s h d -> b h s d")

        query, key = self.rotary_embedding.rotate_queries_and_keys(query, key, seq_dim=2)

        bq, hq, nq, dq = query.shape
        bk, hk, nk, dk = key.shape
        bv, hv, nv, dv = value.shape
        if not (bq == bk == bv and dq == dk == dv):
            raise ValueError(
                "Expected query, key, and value to have the same batch size (dim=0) and "
                f"embedding dimension (dim=3), but got query: {query.shape}, "
                f"key: {key.shape}, and value: {value.shape}."
            )
        elif (hk != hv) or (nk != nv):
            raise ValueError(
                "Expected key and value to have the same size in dimensions 1 and 2, but "
                f"got key: {key.shape} and value: {value.shape}."
            )
        elif hq % hk != 0:
            raise ValueError(
                "Expected query heads to be a multiple of key/value heads, but got "
                f"query: {query.shape} and key/value: {key.shape}."
            )

        if scale is None:
            scale = query.size(-1) ** 0.5
        query = query / scale

        num_head_groups = hq // hk
        query = einops.rearrange(query, "b (h g) n d -> b g h n d", g=num_head_groups)
        similarity = einops.einsum(query, key, "b g h n d, b h s d -> b g h n s")

        i, j = similarity.shape[-2:]

        mask = torch.ones((i, j), dtype=torch.bool).triu(past_length).to(query.device)
        mask_value = -torch.finfo(similarity.dtype).max
        similarity = similarity.masked_fill(mask, mask_value)

        attention = torch.nn.functional.softmax(similarity, dim=-1)
        if dropout > 0.0:
            attention = torch.nn.functional.dropout(attention, p=dropout)

        out = einops.einsum(attention, value, "b g h n s, b h s d -> b g h n d")

        out = einops.rearrange(out, "b g h n d -> b n (h g) d")

        attn_weights = None
        if need_weights:
            attn_weights = einops.rearrange(attention, "b g h n s -> b n s (h g)")
            if average_attn_weights:
                attn_weights = attn_weights.mean(dim=1)

        return out, attn_weights


if __name__ == '__main__':
    embedding = torch.randn(size=(2, 48, 384))
    model = MultiHeadAttention_MGQA(d_model=384, attention_head_num=6)
    result = model(embedding)
