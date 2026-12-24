import einops
import torch
from einops.layers.torch import Rearrange
from torch import nn
from 第十三章.moudles import mhsa
class ExtractLatentTokens(torch.nn.Module):
    """
    提取潜在表示（Latent Tokens）的模块。

    这个模块用于从输入张量中提取一部分作为潜在表示，通常用于生成模型中，
    例如变分自编码器（VAE）或者生成对抗网络（GAN）中的潜在空间操作。

    属性：
    grid_size (int): 网格的大小，用于确定从输入张量中提取潜在表示的起始位置。
    """
    def __init__(self, grid_size):
        """
        初始化 ExtractLatentTokens 模块。

        参数：
        grid_size (int): 网格的大小，这个值的平方将用于确定输入张量中
                        从哪个位置开始提取潜在表示。
        """
        super(ExtractLatentTokens, self).__init__()
        self.grid_size = grid_size

    def forward(self, x):
        """
        前向传播方法，从输入张量中提取潜在表示。

        参数：
        x (torch.Tensor): 输入张量，通常包含了数据的完整表示。

        返回：
        torch.Tensor: 提取的潜在表示张量，包含了从输入张量中指定位置开始的
                     所有元素。
        """
        # 计算提取起始位置的索引，即 grid_size 的平方
        start_index = self.grid_size ** 2

        # 返回从 start_index 开始到 x 结束的切片，即提取的潜在表示
        return x[:, start_index:]

import config
class Encoder(nn.Module):
    def __init__(self,config = config.Config,positional_embedding = 0):
        super(Encoder, self).__init__()
        in_channels = config.in_channels
        self.image_size = config.image_size
        d_model = self.d_model = self.width = config.d_model
        self.num_heads = config.num_heads
        num_layers = self.num_layers = config.num_layers
        self.patch_size = config.patch_size

        self.token_size =  config.token_size#
        self.patch_embed = torch.nn.Conv2d(in_channels=in_channels,out_channels=self.width,kernel_size= self.patch_size,stride= self.patch_size,bias = True)

        # 图像补丁的位置嵌入     #torch.Size([49, 384])
        self.positional_embedding = positional_embedding  #[ 7*7, 384 ]

        self.ln_pre_norm = torch.nn.RMSNorm(self.d_model)
        self.transformer = torch.nn.ModuleList([mhsa.EncoderBlock(d_model = self.d_model,attention_head_num=self.num_heads) for _ in range(num_layers)])
        self.ln_post_norm = torch.nn.RMSNorm(self.d_model)

# 将模型维度投影到标记维度,我想使用这个的目的，主要是由于输入的维度不可控，所以就用这折中的办法
        self.conv_out = nn.Conv2d(self.width, self.token_size, kernel_size=1, bias=True)

    def forward(self,pixel_values,latent_tokens = 0):
        """
        这段代码定义了一个图像编码器，它将输入的图像像素值编码成潜在标记序列。
        这个过程包括将图像分割成补丁，嵌入到潜在维度，然后通过Transformer块进行处理，最后将模型维度投影到标记维度。
                将图像编码成潜在标记序列

                :param pixel_values torch.Tensor: 要编码的图像的像素值
                :param latent_tokens torch.Tensor: 初始潜在标记序列
                """
        # 从输入中获取批次大小
        B, _, _, _ = pixel_values.shape
        x = pixel_values
        x = self.patch_embed(x)# torch.Size([2, 384, 7, 7])
        x = einops.rearrange(x,"b c h w -> b (h w) c")  #torch.Size([2, 49, 384])
        # 添加位置嵌入
        x = x + self.positional_embedding.to(x.dtype)

        x = self.ln_pre_norm(x)
        for layer in self.transformer:
            x = layer(x,past_length = 1024)
        x = self.ln_post_norm(x)    ##[-1, 12 , 384] [B T C]

        return x

if __name__ == '__main__':
    image = torch.randn(size=(2, 1, 28, 28))
    latent_tokens = torch.randn(size=(12,384))  #这个是我需要留下来的东西吗？
    Encoder()(image,latent_tokens)
