import torch
import torch.nn as nn
import torch.optim as optim

from moudle import attention_moudle,feedforward_layer
class EncoderBlock(torch.nn.Module):
    def __init__(self,d_model = 128,attention_head_num = 4,hidden_dropout = 0.1):
        super().__init__()
        self.hidden_dropout = hidden_dropout
        assert d_model%attention_head_num == 0,print("d_model % n_head must be Zero")
        self.d_model = d_model
        self.attention_head_num = attention_head_num
        self.per_head_num = d_model//attention_head_num

        self.input_layernorm = torch.nn.RMSNorm(d_model)
        self.mha = attention_moudle.MultiHeadAttention_MLA(d_model,attention_head_num)

        self.post_attention_layernorm = torch.nn.RMSNorm(d_model)
        self.mlp = feedforward_layer.Swiglu(hidden_size=d_model)

    def forward(self,x, past_length = 0):
        residual = x

        embedding = self.input_layernorm(x)

        embedding = self.mha(embedding,past_length=past_length)
        embedding = torch.nn.functional.dropout(embedding,p = self.hidden_dropout)
        layernorm_output = self.post_attention_layernorm(embedding + residual)
        mlp_output = self.mlp(layernorm_output)

        output = torch.nn.functional.dropout(mlp_output, p=self.hidden_dropout)
        output = residual + output

        return output

# 定义模型
class DNN(torch.nn.Module):
    def __init__(self, input_size = 40, hidden_size = 128, output_size = 8):
        super(DNN, self).__init__()
        self.hidden = torch.nn.Linear(input_size, hidden_size)
        self.encoder_block = EncoderBlock(d_model = hidden_size, attention_head_num = 4)
        self.relu = torch.nn.ReLU()
        self.output = torch.nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = torch.unsqueeze(x, 1)
        x = self.hidden(x)
        x = self.encoder_block(x, past_length=0)
        x = torch.nn.Flatten()(x)
        x = self.relu(x)
        x = self.output(x)
        return x
