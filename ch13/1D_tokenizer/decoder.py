import einops
import torch
from einops.layers.torch import Rearrange
from torch import nn
import torch
from torch.nn.functional import embedding

from 第十三章.moudles import mhsa
import config
class RemoveLatentTokens(nn.Module):
    def __init__(self, grid_size):
        super().__init__()
        self.grid_size = grid_size

    def forward(self, x):
        return x[:, 0 : self.grid_size**2]


class Decoder(nn.Module):
    def __init__(self,config = config.Config,positional_embedding = 0):
        super().__init__()
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        self.grid_size = self.image_size // self.patch_size
        self.num_latent_tokens = config.num_latent_tokens
        d_model = self.d_model = self.width = config.d_model
        self.token_size = config.token_size
        self.num_heads = config.num_heads
        num_layers = self.num_layers = config.num_layers

        # project token dim to model dim
        self.decoder_embed = nn.Linear(self.width, self.width, bias=True)
        self.positional_embedding = positional_embedding  #[ 7*7, 384 ]

        self.ln_pre_norm = torch.nn.RMSNorm(self.d_model)
        self.transformer = torch.nn.ModuleList([mhsa.EncoderBlock(d_model = self.d_model,attention_head_num=self.num_heads) for _ in range(num_layers)])
        self.ln_post_norm = torch.nn.RMSNorm(self.d_model)

        self.ffn = torch.nn.Conv2d(self.d_model, 3 * self.patch_size**2, 1, padding=0, bias=True)
        self.conv_out = torch.nn.Conv2d(3,config.in_channels,3,padding=1)

    def forward(self, z_q):

        # embed tokens in model dim

        x = self.decoder_embed(z_q)   #torch.Size([2, 49, 384])

        #torch.Size([2, 12, 384])
        x = x + self.positional_embedding

        x = self.ln_pre_norm(x)
        for layer in self.transformer:
            x = layer(x,past_length = 1024)

        x = einops.rearrange(x, "B (H W) C -> B C H W",H = self.grid_size)

        x = self.ffn(x)
        x = einops.rearrange(x,"B (P1 P2 C) H W -> B C (H P1) (W P2)",P1=self.patch_size,P2=self.patch_size)

        x = self.conv_out(x)

        return x




if __name__ == '__main__':
    cfg = config.Config()
    embedding = torch.rand(size=(2,12,384))

    z_q = Decoder(config=cfg)(embedding)
    print(z_q.shape)






