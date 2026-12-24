import torch,einops

# 定义一个名为pixel_shuffle的函数，它接受一个输入张量x和一个缩放因子scale_factor，默认值为2。
def pixel_shuffle(x, scale_factor=2):
    # 使用einops.rearrange函数将输入张量x从(batch, channel, height, width)格式重新排列为(batch, height, width, channel)格式。
    x = einops.rearrange(x,"b c h w -> b h w c")
    # 获取重新排列后张量的维度信息，分别是批次大小n，宽度w，高度h和通道数c。
    n, w, h, c = x.size()

    # 再次使用einops.rearrange函数将张量按照(scale_factor, scale_factor)的块进行重组，并将通道数扩展为原来的(scale_factor * scale_factor)倍。
    x = einops.rearrange(x,"b h (w s) c -> b h w (c s)",s = scale_factor)
    # 调整张量的维度顺序，使其变为(batch, width, height, channel)格式，并确保数据在内存中是连续的。
    x = x.permute(0, 2, 1, 3).contiguous()
    # 调整张量的形状，使其高度和宽度分别除以缩放因子，通道数乘以缩放因子的平方。
    x = x.view(n, int(h // scale_factor), int(w // scale_factor),int(c * (scale_factor * scale_factor)))

    # 再次调整张量的维度顺序，使其变为(batch, height, width, channel)格式，并确保数据在内存中是连续的。
    x = x.permute(0, 2, 1, 3).contiguous()
    # 最后，使用einops.rearrange函数将张量重新排列回(batch, channel, height, width)格式。
    x = einops.rearrange(x,"b h w c-> b c h w")
    # 返回处理后的张量。
    return x


import torch
import einops

class PatchEmbedding(torch.nn.Module):
    def __init__(self, image_size, in_channels, patch_size = 14 , embed_dim = 312, dropout=0.):
        super(PatchEmbedding, self).__init__()
        # patch_embed相当于做了一个卷积
        self.patch_embed = torch.nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size, bias=False)
        self.drop = torch.nn.Dropout(dropout)

    def forward(self, x):
        # x[4, 3, 224, 224]
        x = self.patch_embed(x)
        # x [4, 16, 32, 32]
        # x:[n,embed_dim,h',w']
        x = x.flatten(2)  # 将x拉直，h'和w'合并   [n,embed,h'*w']   #x [4, 16, 1024]
        x = x.permute(0, 2, 1)  # [n,h'*w',embed]      #x [4, 1024, 16]

        return x

if __name__ == '__main__':
    image = torch.randn(size=(2,3,224,224))
    image_token = PatchEmbedding(224,3)(image)
    print(image_token.shape)

    image = pixel_shuffle(image)
    image_token = PatchEmbedding(112,12)(image)
    print(image_token.shape)

