import torch
from 第十三章_speed2text.moudle import layers
from 第十三章_speed2text.moudle.utils import *
import einops.layers.torch as elt
from einops import rearrange, repeat, reduce, pack, unpack

from 第十三章_speed2text import all_config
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


class GLMBlock(torch.nn.Module):
    def __init__(self,dim = model_cfg.dim,heads = model_cfg.head_num,qk_rmsnorm = model_cfg.qk_rmsnorm):
        super().__init__()

        self.heads = heads
        dim_head = dim//heads     #这个就是每个head的维度
        self.causal = model_cfg.causal  #这个是做因果关系的cause，我的认为就是呈现一个三角归纳和递归计算
        qk_scale = 4
        self.scale = (dim_head ** -0.5) if not qk_rmsnorm else qk_scale #这里的qk_scale是除以的缩小倍数

        self.norm = layers.LayerNorm(dim)

        ff_mult = 4     #这个是在feedford上放大的倍数
        self.fused_dims = (dim,dim_head,dim_head,(dim * ff_mult * 2))
        self.fused_attn_ff_proj = torch.nn.Linear(dim, sum(self.fused_dims), bias=False)

        self.qk_rmsnorm = qk_rmsnorm
        if qk_rmsnorm:
            self.q_scale = torch.nn.Parameter(torch.ones(dim_head))
            self.k_scale = torch.nn.Parameter(torch.ones(dim_head))

        #下面是做RotaryEmbedding
        self.rotary_emb = layers.RotaryEmbedding(dim_head, scale_base=model_cfg.xpos_scale_base, use_xpos=model_cfg.use_xpos and model_cfg.causal)

        self.attn_out = torch.nn.Linear(dim, dim, bias=False)

        self.ff_out = torch.nn.Sequential(layers.SwiGLU(),torch.nn.Dropout(model_cfg.drop_ratio),torch.nn.Linear((dim * ff_mult), dim, bias=False)) #注意这里输入的维度不要乘2
    def forward(self,x,mask = None):
        n = seq_length = x.shape[1];
        device = x.device

        x = self.norm(x)
        q, k, v, ff = self.fused_attn_ff_proj(x).split(self.fused_dims, dim=-1) #  ([3, 128, 512])  ([3, 128, 64])   ([3, 128, 64])   ([3, 128, 4096])

        q = elt.Rearrange("b n (h d) -> b h n d",h = self.heads)(q)    #head_dim = [3 8 128 64]

        if self.qk_rmsnorm:
            q,k = map(layers.l2norm,(q,k))
            q = q * self.q_scale;k = k * self.k_scale

        pos_emb, scale = self.rotary_emb(n, device=device)

        q = self.apply_rotary_pos_emb(pos_emb, q, scale)
        k = self.apply_rotary_pos_emb(pos_emb, k, scale ** -1)

        sim = torch.einsum("b h i d, b j d -> b h i j",q, k) * self.scale

        #这里是加上pad_mask计算,把0的位置全部填充了
        if mask != None:
            mask = elt.Rearrange('b j -> b 1 1 j')(mask)#rearrange(mask, 'b j -> b 1 1 j')
            sim = sim.masked_fill(~mask, -torch.finfo(sim.dtype).max)

        #这里是加上递归mask计算
        if self.causal:
            causal_mask = torch.ones((n, n), device=device, dtype=torch.bool).triu(1)
            sim = sim.masked_fill(causal_mask, -torch.finfo(sim.dtype).max)

        #下面开始计算attention
        attention_score = torch.softmax(sim,dim=-1)
        attention_score = torch.nn.Dropout(model_cfg.drop_ratio)(attention_score)

        out = torch.einsum("b h i j, b j d -> b h i d", attention_score, v)
        out = elt.Rearrange("b h n d -> b n (h d)")(out)

        out = self.attn_out(out)
        attn_out = self.attn_out(out)
        ff_out = self.ff_out(ff)

        return attn_out + ff_out

    def apply_rotary_pos_emb(self,pos, t, scale=1.):
        def rotate_half(x):
            x1, x2 = x.chunk(2, dim=-1)
            return torch.cat((-x2, x1), dim=-1)
        #return (t * torch.cos(pos.clone()) * scale) + (rotate_half(t) * torch.sin(pos.clone()) * scale)
        return (t * pos.cos() * scale) + (rotate_half(t) * pos.sin() * scale)

class GLMSimple(torch.nn.Module):
    def __init__(self,dim = model_cfg.dim,num_tokens = model_cfg.num_tokens,device = all_config.device):
        super().__init__()
        self.num_tokens = num_tokens
        self.causal = model_cfg.causal
        self.device = device

        self.token_emb = torch.nn.Embedding(num_tokens,dim)
        self.layers = torch.nn.ModuleList([])

        for _ in range(model_cfg.depth):
            block = GLMBlock()
            self.layers.append(block)

        self.to_logits = torch.nn.Linear(dim, num_tokens, bias=False)
        self.reshape_layer = ReshapeImageLayer()
        self.merge_norm = layers.LayerNorm(dim)
    def forward(self,x,image = None):

        if not self.causal:
            mask = x > 0
            x = x.masked_fill(~mask, 0)
        else:
            mask = None
        x = self.token_emb(x)

        image = self.reshape_layer(image)

        for layer in self.layers:
            x += image
            x = self.merge_norm(x)
            x = x + layer(x, mask = mask)

        x = torch.nn.Dropout(0.1)(x)
        logits = self.to_logits(x)

        return logits

    @torch.no_grad()
    def generate(
            self,            seq_len,            image=None,            temperature=1.,            filter_logits_fn=top_k,
            filter_thres=0.99,            pad_value=0.,            eos_token=2,            return_seq_without_prompt=True, #这个的作用是在下面随机输出的时候，把全部的字符输出
    ):

        # 这里是我后加上去的,输入进来可以是list
        image = torch.tensor(image,dtype=torch.float).float()
        image = torch.unsqueeze(image,dim=0)
        image = image.to(self.device)

        prompt = torch.tensor([1])
        prompt = prompt.to(self.device)

        prompt, leading_dims = pack([prompt], '* n')

        n, out = prompt.shape[-1], prompt.clone()

        #wrapper_fn = identity if not use_tqdm else tqdm
        sample_num_times = max(1, seq_len - prompt.shape[-1])

        for _ in (range(sample_num_times)):
            logits = self.forward(out,image)
            logits = logits[:, -1]

            sample = gumbel_sample_once(logits, temperature=temperature, dim=-1)

            out, _ = pack([out, sample], 'b *')
            if exists(eos_token):
                is_eos_tokens = (out == eos_token)

                if is_eos_tokens.any(dim=-1).all():
                    break

        out, = unpack(out, leading_dims, '* n')
        if not return_seq_without_prompt:
            return out

        return out[..., n:]

if __name__ == '__main__':

    image = torch.randn(size=(1,128,688)).to("cuda")
    token = torch.randint(0,1024,(1,5)).to("cuda")
    model = GLMSimple().to("cuda")
    model.forward(token,image)

    total = sum([param.nelement() for param in model.parameters()])
    print("Number of parameter: %.2f" % (total))
