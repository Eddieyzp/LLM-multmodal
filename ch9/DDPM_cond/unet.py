import torch
import utils
import moudle
from einops import rearrange
#https://zhuanlan.zhihu.com/p/572161541
class Unet(torch.nn.Module):
    def __init__(
            self,
            dim,
            init_dim=None,
            out_dim=None,
            dim_mults=(1, 2, 4, 8),
            channels=1,
            with_time_emb=True,
            resnet_block_groups=8,
            use_convnext=False,
            convnext_mult=2,
    ):
        super().__init__()

        # determine dimensions
        self.channels = channels

        init_dim = utils.default(init_dim, dim // 3 * 2)
        self.init_conv = torch.nn.Conv2d(channels, init_dim, 3, padding=1)

        dims = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        if use_convnext:
            pass
            #block_klass = partial(ConvNextBlock, mult=convnext_mult)
        else:
            pass
            #block_klass = partial(ResnetBlock, groups=resnet_block_groups)
        block_klass = moudle.ResnetBlock

        # time embeddings
        if with_time_emb:
            time_dim = dim * 4
            self.time_mlp = torch.nn.Sequential(
                moudle.SinusoidalPositionEmbeddings(dim),
                torch.nn.Linear(dim, time_dim),
                torch.nn.GELU(),
                torch.nn.Linear(time_dim, time_dim),
            )
        else:
            time_dim = None
            self.time_mlp = None

        # layers
        self.downs = torch.nn.ModuleList([])
        self.ups = torch.nn.ModuleList([])
        num_resolutions = len(in_out)

        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)

            self.downs.append(
                torch.nn.ModuleList(
                    [
                        block_klass(dim_in, dim_out, time_emb_dim=time_dim),
                        block_klass(dim_out, dim_out, time_emb_dim=time_dim),
                        utils.Residual(moudle.PreNorm(dim_out, moudle.Attention(dim_out))),
                        utils.Downsample(dim_out) if not is_last else torch.nn.Identity(),
                    ]
                )
            )

        mid_dim = dims[-1]
        self.mid_block1 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)
        self.mid_attn = utils.Residual(moudle.PreNorm(mid_dim, moudle.Attention(mid_dim)))
        self.mid_block2 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = ind >= (num_resolutions - 1)

            self.ups.append(
                torch.nn.ModuleList(
                    [
                        block_klass(dim_out * 2, dim_in, time_emb_dim=time_dim),
                        block_klass(dim_in, dim_in, time_emb_dim=time_dim),
                        utils.Residual(moudle.PreNorm(dim_in, moudle.Attention(dim_in))),
                        utils.Upsample(dim_in) if not is_last else torch.nn.Identity(),
                    ]
                )
            )

        out_dim = utils.default(out_dim, channels)
        self.final_conv = torch.nn.Sequential(
            block_klass(dim, dim), torch.nn.Conv2d(dim, out_dim, 1)
        )

        #here is label embedding
        self.label_embedding = torch.nn.Embedding(num_embeddings=10,embedding_dim=784)
        self.label_norm = torch.nn.BatchNorm2d(num_features=112)

    def forward(self, x, time,lab = 0.):

        x = self.init_conv(x)

        t = self.time_mlp(time) if utils.exists(self.time_mlp) else None
        h = []

        # downsample
        for block1, block2, attn, downsample in self.downs:
            x = block1(x, t)
            x = block2(x, t)
            x = attn(x)
            h.append(x)

            x = downsample(x)

        # bottleneck
        x = self.mid_block1(x, t)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t)

        # merge lab in x
        lab = lab[:,None]
        label_embedding = self.label_embedding(lab)
        label_embedding = rearrange(label_embedding,"b 1 (h w) -> b 1 h w",h = 28)
        x = self.label_norm(x + label_embedding)

        # upsample
        for block1, block2, attn, upsample in self.ups:
            _h = h.pop()

            x = torch.cat((x, _h), dim=1)
            x = block1(x, t)
            x = block2(x, t)
            x = attn(x)
            x = upsample(x)

        return self.final_conv(x)


if __name__ == '__main__':
    image = torch.randn(size=(10,1,28,28))
    time_embed = (torch.randint(0,200,size=(10,)))
    label = (torch.randint(0,9,size=(10,)))

    Unet(dim=28)(image,time_embed,label)



