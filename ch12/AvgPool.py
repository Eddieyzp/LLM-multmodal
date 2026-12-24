import torch.nn as nn
import torch.nn.functional as F
import torch
from einops import rearrange, repeat
class AvgPoolProjector(nn.Module):

    def __init__(
            self,
            layer_num: int = 2,
            query_num: int = 36,    #这里是输出的seq_length
            mm_hidden_size: int = 384,  #图片经过patch_embedding后的d_model，也就是输入的维度
            llm_hidden_size: int = 384, #语言模型的d_model,也就是输出的维度
    ):
        super().__init__()
        self.layer_num = layer_num
        self.query_num = query_num
        self.mm_hidden_size = mm_hidden_size
        self.llm_hidden_size = llm_hidden_size
        self.build_net()

    def build_net(self):
        hw = int(self.query_num ** 0.5)
        sampler = nn.AdaptiveAvgPool2d((hw, hw))
        self.sampler = sampler
        modules = [nn.Linear(self.mm_hidden_size, self.llm_hidden_size)]
        for _ in range(1, self.layer_num):
            modules.append(nn.GELU())
            modules.append(nn.Linear(self.llm_hidden_size, self.llm_hidden_size))
        modules.append(torch.nn.RMSNorm(self.llm_hidden_size))
        self.mlp_projector = nn.Sequential(*modules)

    def forward(self, visual_feat: torch.Tensor):
        batch_size, seq_len, h_dim = visual_feat.shape  # 576
        # 计算平方根并断言它必须是整数
        root = seq_len ** 0.5
        assert float(int(root)) == root, f"{seq_len}的平方根不是整数"

        hw = int(seq_len ** 0.5)  # 24
        shaped_visual_feat = rearrange(visual_feat, "b (h w) d -> b d h w", h=hw,w=hw)  # torch.Size([64, 1024, 24, 24])
        pooled_visual_feat = self.sampler(shaped_visual_feat)  # torch.Size([64, 1024, 12, 12])
        reshaped_visual_feat = rearrange(pooled_visual_feat, "b d h w -> b (h w) d")  # [64, 144, 1024]
        output_feat = self.mlp_projector(reshaped_visual_feat)  # [64, 144, 4096])
        return output_feat

if __name__ == '__main__':
    embedding = torch.randn(size=(2, 49, 384))
    avg_pool = AvgPoolProjector()
    pooled = avg_pool(embedding)
    print(pooled.shape)


