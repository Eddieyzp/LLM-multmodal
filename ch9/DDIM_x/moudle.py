import torch,math
import utils
from einops import rearrange,reduce
class SinusoidalPositionEmbeddings(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)


        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

"-------------------------Resnet module-----------------------------------------------"
class Block(torch.nn.Module):
    def __init__(self, dim, dim_out):
        super().__init__()
        self.proj = torch.nn.Conv2d(dim, dim_out, 3, padding=1)
        #self.norm = torch.nn.GroupNorm(groups, dim_out)
        self.norm = torch.nn.BatchNorm2d(num_features=dim_out)
        self.act = torch.nn.SiLU()

    def forward(self, x, scale_shift=None):
        x = self.proj(x)
        x = self.norm(x)

        if utils.exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift

        x = self.act(x)
        return x

class ResnetBlock(torch.nn.Module):
    """Deep Residual Learning for Image Recognition"""

    def __init__(self, dim, dim_out, *, time_emb_dim=None):   #这里原来是groups=8
        super().__init__()
        self.mlp = (
            torch.nn.Sequential(torch.nn.SiLU(), torch.nn.Linear(time_emb_dim, dim_out))
            if utils.exists(time_emb_dim)
            else None
        )

        self.block1 = Block(dim, dim_out)
        self.block2 = Block(dim_out, dim_out)
        self.res_conv = torch.nn.Conv2d(dim, dim_out, 1) if dim != dim_out else torch.nn.Identity()

    def forward(self, x, time_emb=None):
        h = self.block1(x)

        if utils.exists(self.mlp) and utils.exists(time_emb):
            time_emb = self.mlp(time_emb)
            h = rearrange(time_emb, "b c -> b c 1 1") + h

        h = self.block2(h)
        return h + self.res_conv(x)

"-------------------------Attention module-----------------------------------------------"
class Attention(torch.nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = torch.nn.Conv2d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = torch.nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(
            lambda t: rearrange(t, "b (h c) x y -> b h c (x y)", h=self.heads), qkv
        )
        q = q * self.scale

        sim = torch.einsum("b h d i, b h d j -> b h i j", q, k)
        sim = sim - sim.amax(dim=-1, keepdim=True).detach()
        attn = sim.softmax(dim=-1)

        out = torch.einsum("b h i j, b h d j -> b h i d", attn, v)
        out = rearrange(out, "b h (x y) d -> b (h d) x y", x=h, y=w)
        return self.to_out(out)


"-----------------------------一些杂的 moudle----------------------------------------------"
class PreNorm(torch.nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = torch.nn.BatchNorm2d(dim)

    def forward(self, x):
        x = self.norm(x)
        return self.fn(x)





if __name__ == '__main__':
    #time_embed = SinusoidalPositionEmbeddings(dim=28)(torch.randint(0,200,size=(3,)))
    #print(time_embed.shape)

    image = torch.randn(size=(10,1,28,28))
    img = ResnetBlock(dim=1,dim_out=3)(image)
    print(img.shape)



