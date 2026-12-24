import torch
import einops
from einops.layers.torch import Rearrange,Reduce

def pair(t):
    return t if isinstance(t, tuple) else (t, t)


class ViT3D(torch.nn.Module):
    def __init__(self, image_size, image_patch_size, frames, frame_patch_size, dim, pool='cls', channels=3):
        super().__init__()  # 调用父类的初始化方法

        # 将输入的图像大小转换为高度和宽度
        image_height, image_width = pair(image_size)  # 例如: (128, 128)

        # 将输入的图像块大小转换为高度和宽度
        patch_height, patch_width = pair(image_patch_size)  # 例如: (16, 16)

        # 断言确保图像的高度和宽度可以被块的高度和宽度整除
        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'

        # 断言确保帧数可以被帧块大小整除
        assert frames % frame_patch_size == 0, 'Frames must be divisible by frame patch size'  # 例如: 16帧, 每2帧一个块

        # 计算总的块数（考虑图像和帧的维度）
        num_patches = (image_height // patch_height) * (image_width // patch_width) * (frames // frame_patch_size)

        # 计算每个块的维度（考虑通道数、块的高度、宽度和帧块大小）
        patch_dim = channels * patch_height * patch_width * frame_patch_size  # 例如: 3*16*16*2=1536

        # 断言确保池化类型是'cls'（类标记）或'mean'（平均池化）
        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'

        # 定义从输入到块嵌入的序列模型
        self.to_patch_embedding = torch.nn.Sequential(
            # 重新排列张量的维度以适应3D视频数据
            Rearrange('b (f pf) (h p1) (w p2) c -> b (f h w) (p1 p2 pf c)', p1=patch_height, p2=patch_width,
                      pf=frame_patch_size),
            # 对重新排列后的数据进行层归一化
            torch.nn.RMSNorm(patch_dim),
            # 线性变换，将块维度转换为指定的隐藏维度（例如: 1536 -> 1024）
            torch.nn.Linear(patch_dim, dim),
        )

    # 定义前向传播方法
    def forward(self, x):
        # 将输入数据通过定义的序列模型，得到块嵌入
        x = self.to_patch_embedding(x.float())
        return x  # 返回处理后的数据


if __name__ == '__main__':
    image = torch.rand(2,96, 112, 112, 3)
    embedding = ViT3D(112,16,96,16,dim=384)(image)
    print(embedding.shape)
