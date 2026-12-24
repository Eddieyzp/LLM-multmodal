from torch import Tensor
import torch, math, einops
from moudle import attention_moudle,feedforward_layer

from 第五章 import baseMOE
class EncoderBlock(torch.nn.Module):
    def __init__(self, d_model, num_heads):
        super(EncoderBlock, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.attention_norm = torch.nn.RMSNorm(d_model)
        self.self_attention = attention_moudle.MultiHeadAttention(d_model, num_heads)
        self.ffn = feedforward_layer.Swiglu(d_model)
        #self.ffn = baseMOE.SparseMoE(d_model,4,2)

    def forward(self, embedding):
        residual = embedding

        embedding = self.attention_norm(embedding)
        embedding = self.self_attention(embedding)
        embedding = self.ffn(embedding)

        return embedding + residual


class Encoder(torch.nn.Module):
    def __init__(self, d_model, num_heads, num_layers = 3):
        super(Encoder, self).__init__()
        self.layers = torch.nn.ModuleList([EncoderBlock(d_model, num_heads) for _ in range(num_layers)])

    def forward(self, embedding):
        for layer in self.layers:
            embedding = layer(embedding)

        return embedding




if __name__ == '__main__':
    embedding = torch.randn(size=(2, 48, 312))
    model = Encoder(d_model=312, num_heads=6)
    result = model(embedding)
    print(result.shape)
