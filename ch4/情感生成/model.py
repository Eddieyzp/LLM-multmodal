from torch import Tensor
import torch, math, einops
from 第四章 import attention_moudle,feedforward_layer


class EncoderBlock(torch.nn.Module):
    def __init__(self,d_model = 384,attention_head_num = 6,hidden_dropout = 0.1):
        super().__init__()
        self.hidden_dropout = hidden_dropout
        assert d_model%attention_head_num == 0,print("d_model % n_head must be Zero")
        self.d_model = d_model
        self.attention_head_num = attention_head_num
        self.per_head_num = d_model//attention_head_num

        self.input_layernorm = torch.nn.RMSNorm(d_model)
        self.mha = attention_moudle.MultiHeadAttention_MHA(d_model,attention_head_num)

        self.post_attention_layernorm = torch.nn.RMSNorm(d_model)
        self.mlp = feedforward_layer.Swiglu(hidden_size=d_model)

    def forward(self,x, past_length = 1):
        residual = x

        embedding = self.input_layernorm(x)

        embedding = self.mha(embedding,past_length=past_length)
        embedding = torch.nn.functional.dropout(embedding,p = self.hidden_dropout)
        layernorm_output = self.post_attention_layernorm(embedding + residual)  #torch.Size([2, 4, 384])
        mlp_output = self.mlp(layernorm_output)

        output = torch.nn.functional.dropout(mlp_output, p=self.hidden_dropout)
        output = residual + output

        return output

class Encoder(torch.nn.Module):
    def __init__(self, d_model, num_heads, num_layers = 3):
        super(Encoder, self).__init__()
        self.layers = torch.nn.ModuleList([EncoderBlock(d_model, num_heads) for _ in range(num_layers)])

    def forward(self, embedding):
        for layer in self.layers:
            embedding = layer(embedding)

        return embedding


class GeneratorModule(torch.nn.Module):
    def __init__(self, d_model, num_heads,vocab_size = 3120,num_layers = 6):
        super(GeneratorModule, self).__init__()

        self.embedding_layer = torch.nn.Embedding(vocab_size, d_model)
        self.encoder = Encoder(d_model, num_heads,num_layers = num_layers)
        self.logits = torch.nn.Linear(d_model, vocab_size)

    def forward(self, x):
        embedding = self.embedding_layer(x)
        embedding = self.encoder(embedding)
        embedding = torch.nn.Dropout(0.1)(embedding)
        logits = self.logits(embedding)

        return logits

    @torch.no_grad()
    def generate(self, prompt=None, n_tokens_to_gen=20, temperature=1., top_k=3, sample=False, device="cuda"):
        """
        根据给定的提示（prompt）生成一段指定长度的序列。

        参数:
        - seq_len: 生成序列的总长度。
        - prompt: 序列生成的起始提示，可以是一个列表。
        - temperature: 控制生成序列的随机性。温度值越高，生成的序列越随机；温度值越低，生成的序列越确定。
        - eos_token: 序列结束标记的token ID，默认为2。
        - return_seq_without_prompt: 是否在返回的序列中不包含初始的提示部分，默认为True。

        返回:
        - 生成的序列（包含或不包含初始提示部分，取决于return_seq_without_prompt参数的设置）。
        """

        # 将输入的prompt转换为torch张量，并确保它在正确的设备上（如GPU或CPU）。]

        self.eval()
        # prompt = torch.tensor(prompt)
        prompt = prompt.clone().detach().requires_grad_(False).to(device)

        input_ids = prompt
        for token_n in range(n_tokens_to_gen):
            with torch.no_grad():
                indices_to_input = input_ids
                next_token_logits = self.forward(indices_to_input)
                next_token_logits = next_token_logits[:, -1]

            probs = torch.nn.functional.softmax(next_token_logits, dim=-1) * temperature
            (batch, vocab_size) = probs.shape

            if top_k is not None:
                (values, indices) = torch.topk(probs, k=top_k)
                probs[probs < values[:, -1, None]] = 0
                probs = probs / probs.sum(axis=1, keepdims=True)

            if sample:
                next_indices = torch.multinomial(probs, num_samples=1)
            else:
                next_indices = torch.argmax(probs, dim=-1)[:, None]

            input_ids = torch.cat([input_ids, next_indices], dim=1)

        return input_ids




if __name__ == '__main__':
    embedding = torch.randn(size=(2, 48, 312))
    model = Encoder(d_model=312, num_heads=6)
    result = model(embedding)
    print(result.shape)
