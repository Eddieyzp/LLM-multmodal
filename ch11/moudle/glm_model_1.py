import torch
from 第十一章_speed2text.moudle import layers
from 第十一章_speed2text.moudle.utils import *
import einops
from einops import rearrange, repeat, reduce, pack, unpack

from 第十一章_speed2text import all_config
model_cfg = all_config.ModelConfig

class ReshapeImageLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.reshape_layer = torch.nn.Linear(688,model_cfg.dim * 2)

        self.norm = layers.LayerNorm(model_cfg.dim * 2)
        self.act = layers.SwiGLU()

    def forward(self,image):
        image = self.reshape_layer(image)
        image = self.norm(image)
        image = self.act(image)

        image = torch.permute(image,[0,2,1])
        image = torch.nn.AdaptiveAvgPool1d(1)(image)
        image = torch.permute(image,[0,2,1])

        return image

from 第十一章_speed2text.moudle import blocks
class GLMSimple(torch.nn.Module):
    def __init__(self,dim = model_cfg.dim,num_tokens = model_cfg.num_tokens,device = all_config.device):
        super().__init__()
        self.num_tokens = num_tokens
        self.causal = model_cfg.causal
        self.device = device
        self.head_num = model_cfg.head_num
        self.token_emb = torch.nn.Embedding(num_tokens,dim)
        self.layers = torch.nn.ModuleList([])
        self.dim = model_cfg.dim

        self.reshape_layer = torch.nn.Linear(688,model_cfg.dim)
        self.cross_head_talk = torch.nn.Conv2d(self.head_num,self.head_num,kernel_size=1)
        for _ in range(model_cfg.depth):
            block = blocks.ResidualAttention(dim,self.head_num)
            self.layers.append(block)

        self.norm = torch.nn.RMSNorm(dim)
        self.to_logits = torch.nn.Linear(dim, num_tokens, bias=False)

    def forward(self,token_inps,image = None):

        image = self.reshape_layer(image)
        embedding = self.token_emb(token_inps)

        # 这里定一个规则，true的部分，全部被mask掉,这里被扩充成3D的形式，[b,l,1]
        pad_mask = token_inps.eq(0)

        embedding = self.cross_attention(embedding,image,pad_mask)
        for id,layer in enumerate(self.layers):
            embedding = self.norm(embedding)
            embedding = layer(embedding)

        embedding = torch.nn.Dropout(0.1)(embedding)
        logits = self.to_logits(embedding)

        return logits

    def cross_attention(self,embedding,image,pad_mask):
        b,l,d = embedding.shape
        _,i_l,i_d = image.shape
        residual = embedding

        image_mask = torch.zeros(size=(b,i_l),dtype=bool).to(pad_mask.device)
        mask = torch.concat([pad_mask,image_mask],dim=1).unsqueeze(-1).repeat(1,1,(i_l))
        embedding = torch.concat([embedding,image],dim=1)

        embedding = einops.rearrange(embedding,'b l (h d) -> b h l d',h = self.head_num)
        image = einops.rearrange(image,'b w (h d) -> b h w d',h = self.head_num)
        att_weights = torch.einsum('b h l d,b h w d -> b h l w', embedding, image) * (self.dim ** -0.5)
        att_weights = self.cross_head_talk(att_weights)
        att_weights = att_weights.masked_fill(mask.unsqueeze(dim=1), -1e9)
        att_weights = F.softmax(att_weights, dim=-1)
        embedding = torch.einsum('b h l w,  b h w d -> b h l d', att_weights, image)
        embedding = einops.rearrange(embedding,'b h l d -> b l (h d)')

        embedding = residual + embedding[:,:l]
        return embedding


    # def cross_attention(self,embedding,image,pad_mask):
    #     residual = embedding
    #     pad_mask = pad_mask.unsqueeze(-1).repeat(1, 1, image.shape[1]).unsqueeze(1)
    #
    #     embedding = einops.rearrange(embedding,'b l (h d) -> b h l d',h = self.head_num)
    #     image = einops.rearrange(image,'b w (h d) -> b h w d',h = self.head_num)
    #
    #     att_weights = torch.einsum('b h l d,b h w d -> b h l w', embedding, image) * (self.dim ** -0.5)
    #     att_weights = self.cross_head_talk(att_weights)
    #     att_weights = att_weights.masked_fill(pad_mask, -1e9)
    #     att_weights = F.softmax(att_weights, dim=-1)
    #     embedding = torch.einsum('b h l w,  b h w d -> b h l d', att_weights, image)
    #     embedding = residual + einops.rearrange(embedding,'b h l d -> b l (h d)')
    #
    #     return embedding


    @torch.no_grad()
    def generate(                self,            seq_len,            image=None,            temperature=1.,            filter_logits_fn=top_k,
                filter_thres=0.99,            pad_value=0.,            eos_token=2,            return_seq_without_prompt=True, #这个的作用是在下面随机输出的时候，把全部的字符输出
        ):

        # 这里是我后加上去的,输入进来可以是list
        image = torch.tensor(image,dtype=torch.float).float()
        image = torch.unsqueeze(image,dim=0)
        image = image.to(self.device)

        prompt = torch.tensor([[1]])
        prompt = prompt.to(self.device)


        input_ids = prompt
        for token_n in range(seq_len):
            with torch.no_grad():
                indices_to_input = input_ids
                next_token_logits= self.forward(indices_to_input,image)
                next_token_logits = next_token_logits[:, -1]

                probs = torch.nn.functional.softmax(next_token_logits, dim=-1)
                next_indices = torch.argmax(probs, dim=-1)[:, None]

                input_ids = torch.cat([input_ids, next_indices], dim=1)

        return input_ids


if __name__ == '__main__':

    image = torch.randn(size=(2,128,688)).to("cuda")
    token = torch.randint(0,1024,(2,5)).to("cuda")
    model = GLMSimple().to("cuda")
    model.forward(token,image)

    total = sum([param.nelement() for param in model.parameters()])
    print("Number of parameter: %.2f" % (total))
