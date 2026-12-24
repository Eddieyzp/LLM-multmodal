import torch,math
import torch.nn as nn

import einops.layers.torch as elt

# 定义Scaled Dot Product Attention类
class Attention(torch.nn.Module):
    """
    计算'Scaled Dot Product Attention'
    """

    def forward(self, query, key, value, mask=None, dropout=None):
        scores = torch.matmul(query, key.transpose(-2, -1)) \
                 / math.sqrt(query.size(-1))

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        p_attn = torch.nn.functional.softmax(scores, dim=-1)

        if dropout is not None:
            p_attn = dropout(p_attn)

        return torch.matmul(p_attn, value), p_attn

def splite_tensor(tensor,h_head):
    embedding = elt.Rearrange("b l (h d) -> b l h d",h = h_head)(tensor)
    embedding = elt.Rearrange("b l h d -> b h l d", h=h_head)(embedding)
    return embedding

# 定义Multi-Head Attention类
class MultiHeadedAttention(torch.nn.Module):

    def __init__(self, h, d_model, dropout=0.1):
        super().__init__()
        assert d_model % h == 0

        self.d_k = d_model // h
        self.h = h

        self.linear_layers = torch.nn.ModuleList([torch.nn.Linear(d_model, d_model) for _ in range(3)])
        self.output_linear = torch.nn.Linear(d_model, d_model)
        self.attention = Attention()

        self.dropout = torch.nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)

        query, key, value = [l(x).view(batch_size, -1, self.h, self.d_k).transpose(1, 2) for l, x in zip(self.linear_layers, (query, key, value))]

        x, attn = self.attention(query, key, value, mask=mask, dropout=self.dropout)

        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.h * self.d_k)
        return self.output_linear(x)

class PositionalEmbedding(torch.nn.Module):

    def __init__(self, d_model, max_len=512):
        super().__init__()

        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class PositionwiseFeedForward(torch.nn.Module):

    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()

        self.w_1 = torch.nn.Linear(d_model, d_ff)
        self.w_2 = torch.nn.Linear(d_ff, d_model)

        self.dropout = torch.nn.Dropout(dropout)
        self.activation = torch.nn.GELU()

    def forward(self, x):
        return self.w_2(self.dropout(self.activation(self.w_1(x))))


# 定义SublayerConnection类，继承自nn.Module
class SublayerConnection(nn.Module):

    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = torch.nn.LayerNorm(size)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))


class TransformerBlock(torch.nn.Module):
    """
    Transformer = 多头注意力 + 前馈网络，并使用子层连接
    """

    def __init__(self, hidden, attn_heads, feed_forward_hidden, dropout):
        """
        :param hidden: transformer的隐藏层大小
        :param attn_heads: 多头注意力的头数
        :param feed_forward_hidden: 前馈网络的隐藏层大小，通常是4*hidden_size
        :param dropout: dropout率
        """

        super().__init__()  # 调用父类的初始化方法
        self.attention = MultiHeadedAttention(h=attn_heads, d_model=hidden)  # 初始化多头注意力模块
        self.feed_forward = PositionwiseFeedForward(d_model=hidden, d_ff=feed_forward_hidden,
                                                    dropout=dropout)  # 初始化位置相关的前馈网络
        self.input_sublayer = SublayerConnection(size=hidden, dropout=dropout)  # 初始化输入子层连接
        self.output_sublayer = SublayerConnection(size=hidden, dropout=dropout)  # 初始化输出子层连接
        self.dropout = torch.nn.Dropout(p=dropout)  # 初始化dropout层

    def forward(self, x, mask):  # 前向传播方法
        x = self.input_sublayer(x, lambda _x: self.attention.forward(_x, _x, _x, mask=mask))  # 对输入x应用注意力机制，并使用输入子层连接
        x = self.output_sublayer(x, self.feed_forward)  # 对x应用前馈网络，并使用输出子层连接
        return self.dropout(x)  # 返回经过dropout处理的x


# 定义SublayerConnection类，继承自nn.Module
class SublayerConnection(nn.Module):

    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = torch.nn.LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))


class TransformerBlock(nn.Module):
    """
    Transformer = 多头注意力 + 前馈网络，并使用子层连接
    """

    def __init__(self, hidden, attn_heads, feed_forward_hidden, dropout):
        """
        :param hidden: transformer的隐藏层大小
        :param attn_heads: 多头注意力的头数
        :param feed_forward_hidden: 前馈网络的隐藏层大小，通常是4*hidden_size
        :param dropout: dropout率
        """

        super().__init__()  # 调用父类的初始化方法
        self.attention = MultiHeadedAttention(h=attn_heads, d_model=hidden)  # 初始化多头注意力模块
        self.feed_forward = PositionwiseFeedForward(d_model=hidden, d_ff=feed_forward_hidden,
                                                    dropout=dropout)  # 初始化位置相关的前馈网络
        self.input_sublayer = SublayerConnection(size=hidden, dropout=dropout)  # 初始化输入子层连接
        self.output_sublayer = SublayerConnection(size=hidden, dropout=dropout)  # 初始化输出子层连接
        self.dropout = nn.Dropout(p=dropout)  # 初始化dropout层

    def forward(self, x, mask):  # 前向传播方法
        x = self.input_sublayer(x, lambda _x: self.attention.forward(_x, _x, _x, mask=mask))  # 对输入x应用注意力机制，并使用输入子层连接
        x = self.output_sublayer(x, self.feed_forward)  # 对x应用前馈网络，并使用输出子层连接
        return self.dropout(x)  # 返回经过dropout处理的x






