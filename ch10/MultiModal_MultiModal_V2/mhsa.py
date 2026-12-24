import torch
import einops
import math

from modelscope.models.cv.text_driven_segmentation.lseg_vit import attention
#from :https://blog.csdn.net/gitblog_00030/article/details/139540680
from rotary_embedding_torch import RotaryEmbedding

from moudle import attention_moudle
from moudle import feedforward_layer
class EncoderBlock(torch.nn.Module):
    def __init__(self,d_model = 384,attention_head_num = 6,hidden_dropout = 0.1):
        super().__init__()
        self.hidden_dropout = hidden_dropout
        assert d_model%attention_head_num == 0,print("d_model % n_head must be Zero")
        self.d_model = d_model
        self.attention_head_num = attention_head_num
        self.per_head_num = d_model//attention_head_num

        self.input_layernorm = torch.nn.RMSNorm(d_model)


        self.mha = attention_moudle.MultiHeadAttention_MQA(d_model, attention_head_num)


        self.post_attention_layernorm = torch.nn.RMSNorm(d_model)

        self.mlp = feedforward_layer.MOE(dim=d_model)
    def forward(self,x,past_length = 0):
        residual = x

        embedding = self.input_layernorm(x)

        embedding = self.mha(embedding,past_length = past_length)

        embedding = torch.nn.functional.dropout(embedding,p = self.hidden_dropout)

        layernorm_output = self.post_attention_layernorm(embedding + residual)  #torch.Size([2, 4, 384])

        mlp_output = self.mlp(layernorm_output)

        output = torch.nn.functional.dropout(mlp_output, p=self.hidden_dropout)
        output = residual + output

        return output















