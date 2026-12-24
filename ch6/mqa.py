# 导入必要的库
import torch
import torch.nn as nn
import einops  # 一个用于高效操作张量的库
from rotary_embedding_torch import RotaryEmbedding

# 定义MultiHeadAttention_MQA类，继承自torch.nn.Module
class MultiHeadAttention_MQA(torch.nn.Module):
    # 初始化函数
    def __init__(self, d_model, attention_head_num):
        super(MultiHeadAttention_MQA, self).__init__()  # 调用父类的初始化函数
        self.attention_head_num = attention_head_num  # 注意力头的数量
        self.d_model = d_model  # 模型的维度

        # 确保d_model可以被attention_head_num整除
        assert d_model % attention_head_num == 0
        self.scale = d_model ** -0.5  # 缩放因子，用于缩放注意力分数
        self.per_head_dmodel = d_model // attention_head_num  # 每个注意力头的维度

        # 定义一个线性层，用于生成Q、K、V。注意，K和V的维度被减少了。
        self.qkv_layer = torch.nn.Linear(d_model, (d_model + 2 * self.per_head_dmodel))

        # 定义一个旋转嵌入层，用于旋转Q和K
        self.rotary_embedding = RotaryEmbedding(self.per_head_dmodel // 2, use_xpos=True)

        # 定义一个输出线性层
        self.out_layer = torch.nn.Linear(d_model, d_model)

        # 前向传播函数

    def forward(self, embedding, past_length=0):
        B, S, D = embedding.shape  # 获取输入张量的形状：批量大小、序列长度、维度

        # 通过线性层生成Q、K、V
        qky_x = self.qkv_layer(embedding)
        q, k, v = torch.split(qky_x, [self.d_model, self.per_head_dmodel, self.per_head_dmodel], dim=-1)

        # 对Q进行重排，以便每个注意力头都能独立处理其部分
        q = einops.rearrange(q, "b s (h d) -> b h s d", h=self.attention_head_num)

        # 扩展K和V的维度，以便它们可以与Q进行广播操作。这里实现了MQA的关键部分：共享K和V。
        k = k.unsqueeze(2).expand(B, -1, self.attention_head_num, -1).transpose(1, 2)
        v = v.unsqueeze(2).expand(B, -1, self.attention_head_num, -1).transpose(1, 2)

        # 使用旋转嵌入层旋转Q和K
        q, k = self.rotary_embedding.rotate_queries_and_keys(q, k, seq_dim=2)

        # 缩放Q
        q = q * self.scale

        # 计算注意力分数
        sim = einops.einsum(q, k, 'b h i d, b h j d -> b h i j')

        # 创建一个因果掩码，用于遮蔽未来的位置
        i, j = sim.shape[-2:]
        causal_mask = torch.ones((i, j), dtype=torch.bool).triu(past_length).to(embedding.device)
        sim = sim.masked_fill(causal_mask, -torch.finfo(sim.dtype).max)  # 用一个很大的负数遮蔽未来的位置

        # 通过softmax计算注意力权重
        attn = sim.softmax(dim=-1)

        # 使用注意力权重对V进行加权求和，得到输出
        out = einops.einsum(attn, v, 'b h i j, b h j d -> b h i d')

        # 重新排列输出的形状，以便与输入的形状相匹配
        embedding = einops.rearrange(out, "b h s d -> b s (h d)")

        # 通过输出线性层得到最终的输出
        embedding = self.out_layer(embedding)

        return embedding  # 返回输出张量
