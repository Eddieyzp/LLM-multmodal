import torch
import torch.nn as nn
import torch.nn.functional as F

import kan,mhsa
import timm

class ViLT(nn.Module):
    def __init__(self,vocab_size = 3120,num_layers = 6,d_model = 384,attention_head_num = 6,hidden_dropout = 0.1):
        """Full Mamba model."""
        super().__init__()

        self.num_layers = num_layers
        self.hidden_dropout = hidden_dropout
        self.embedding = nn.Embedding(3120, d_model)
        self.patch_embedding = timm.layers.PatchEmbed(28,patch_size=7,in_chans = 1,embed_dim=d_model)
        self.image_patch_num = int((28/7)**2)

        self.layers = torch.nn.ModuleList([mhsa.EncoderBlock(d_model, attention_head_num, hidden_dropout) for _ in range(num_layers)])

        self.split_norm = torch.nn.RMSNorm(d_model)
        self.lm_head = kan.KAN([d_model, vocab_size])

        "这里是我加上一个position_ids，目标是标注输入image与token_embedding方式"
        self.position_embedding = nn.Embedding(2, d_model)

    def forward(self, image,input_token):

        token_embedding = self.embedding(input_token)
        bs, seq_len, dim = token_embedding.shape
        image_embedding = self.patch_embedding(image).to(token_embedding.device)    #[-1, 16, 384]

        bs,seq_len,dim = token_embedding.shape
        img_bs,image_len,dim = image_embedding.shape

        position_ids = torch.concat((torch.zeros(size=(bs,image_len),dtype=torch.int),torch.ones(size=(bs,seq_len),dtype=torch.int)),dim=-1).to(token_embedding.device)
        position_embedding = self.position_embedding(position_ids)
        embedding = torch.cat((image_embedding,token_embedding),dim=1) + position_embedding

        for i in range(self.num_layers):
            #residual = token_embedding
            #这里不能动，需要把信息融合进去
            embedding = self.layers[i](embedding, past_length = image_len)

        embedding = self.split_norm(embedding[:,:11])
        x = torch.nn.functional.dropout(embedding,p=0.1)
        logits = self.lm_head(x)

        return logits


    @torch.no_grad()
    def generate(self,image, prompt=None,n_tokens_to_gen = 20,  temperature=1.,top_k = 3,sample = False,eos_token=2,device = "cuda"):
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
        #prompt = torch.tensor(prompt)
        prompt = prompt.clone().detach().requires_grad_(False).to(device)

        input_ids = prompt
        for token_n in range(n_tokens_to_gen):
            with torch.no_grad():
                indices_to_input = input_ids
                next_token_logits = self.forward(image,indices_to_input)[:, -1]

            probs = F.softmax(next_token_logits, dim=-1) * temperature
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
    token = torch.randint(0,1024,(2,64),dtype=torch.long)
    image = torch.randn(size=(2,1,28,28))
    model = ViLT()
    logits = model(image,token)
    print(logits.shape)





