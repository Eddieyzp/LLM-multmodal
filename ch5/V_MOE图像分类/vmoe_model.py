import torch
from torch import Tensor
import torch, math, einops
from moudle import attention_moudle,feedforward_layer

class PatchEmbed(torch.nn.Module):
    def __init__(self, img_size=28, patch_size=7, in_c=1, embed_dim=312):
        super().__init__()
        """
        此函数用于初始化相关参数
        :param img_size: 输入图像的大小
        :param patch_size: 一个patch的大小
        :param in_c: 输入图像的通道数
        :param embed_dim: 输出的每个token的维度
        :param norm_layer: 指定归一化方式，默认为None
        """
        patch_size = (patch_size, patch_size)  # 16 -> (16, 16)
        self.img_size = img_size = (img_size, img_size)
        self.patch_size = patch_size
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // img_size[1])  # 计算原始图像被划分为(14, 14)个小块
        self.num_patches = self.grid_size[0] * self.grid_size[1]  # 计算patch的个数为14*14=196个
        # 定义卷积层
        self.proj = torch.nn.Conv2d(in_channels=in_c, out_channels=embed_dim, kernel_size=patch_size, stride=patch_size)
        # 定义归一化方式
        self.norm = torch.nn.LayerNorm(embed_dim)

    def forward(self,image):
        """
                此函数用于前向传播
                :param x: 原始图像
                :return: 处理后的图像
                """
        B, C, H, W = image.shape

        # 检查图像高宽和预先设定是否一致，不一致则报错
        assert H == self.img_size[0] and W == self.img_size[
            1], f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        # 对图像依次作卷积、展平和调换处理: [B, C, H, W] -> [B, C, HW] -> [B, HW, C]
        x = self.proj(image).flatten(2).transpose(1, 2)
        # 归一化处理
        #x = self.norm(x)
        return x


from 第五章 import baseMOE
class VITBlock(torch.nn.Module):
    def __init__(self, d_model, num_heads):
        super(VITBlock, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.attention_norm = torch.nn.RMSNorm(d_model)
        self.self_attention = attention_moudle.MultiHeadAttention(d_model, num_heads)
        self.ffn = baseMOE.SparseMoE(d_model,4,2)

    def forward(self, embedding):
        residual = embedding

        embedding = self.attention_norm(embedding)
        embedding = self.self_attention(embedding)
        embedding = self.ffn(embedding)

        return embedding + residual


class VIT(torch.nn.Module):
    def __init__(self,dim = 312):
        super(VIT, self).__init__()
        self.patch_embedding = PatchEmbed()
        self.position_embedding = torch.nn.Parameter(torch.rand(1, 16, dim))
        self.vit_layers = VITBlock(d_model=312, num_heads=6)
        self.logits_layer = torch.nn.Linear(4992,10)
    def forward(self, x):
        embedding = self.patch_embedding(x) + self.position_embedding
        embedding = self.vit_layers(embedding)
        embedding = torch.nn.Flatten()(embedding)
        logits = self.logits_layer(embedding)

        return logits




if __name__ == '__main__':
    image = torch.randn(size=(2,1,28,28))
    model = VIT()
    result = model(image)
    print(result.shape)

