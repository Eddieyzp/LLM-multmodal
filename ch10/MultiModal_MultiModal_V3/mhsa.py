import torch
import einops
import math
from moudle import attention_moudle
from moudle import feedforward_layer

def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class EncoderBlock(torch.nn.Module):
    def __init__(self,emb_size = 64,head_num = 4):
        super().__init__()

        self.emb_size = emb_size
        self.head_num = head_num

        self.adaLN_modulation = torch.nn.Sequential(
            torch.nn.Conv1d(in_channels=16,out_channels=6,kernel_size=3,padding=1),
            torch.nn.Linear(emb_size, emb_size * 2, bias=True),torch.nn.SiLU(),
            torch.nn.Linear(emb_size * 2, emb_size, bias=True)
        )

        d_model, attention_head_num = emb_size,head_num
        self.layer_norm = torch.nn.RMSNorm(emb_size)
        self.mha = attention_moudle.MultiHeadAttention_MQA(d_model, attention_head_num)
        self.mlp = feedforward_layer.Swiglu(hidden_size=d_model)
        self.last_norm = torch.nn.RMSNorm(emb_size)

    def forward(self,x,cond):
        x_residual = x.clone()
        cond = self.adaLN_modulation(cond)
        gamma1_val, beta1_val, alpha1_val, gamma2_val, beta2_val, alpha2_val = torch.split(cond,split_size_or_sections=1,dim=1)

        x = self.layer_norm(x)
        x = modulate(x,gamma1_val,beta1_val)

        x = self.mha(x)

        x *= alpha1_val
        x += x_residual

        x_residual = x.clone()
        x = modulate(x,gamma2_val,beta2_val)
        x = self.mlp(x) * alpha2_val
        x = self.last_norm(x_residual + x)
        return x















