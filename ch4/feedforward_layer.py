import torch
from st_moe_pytorch import MoE
from st_moe_pytorch import SparseMoEBlock

class Swiglu(torch.nn.Module):

    def __init__(self, hidden_size=312, add_bias_linear=False):
        super(Swiglu, self).__init__()

        self.add_bias = add_bias_linear
        self.hidden_size = hidden_size
        # Project to 4h. If using swiglu double the output width, see https://arxiv.org/pdf/2002.05202.pdf
        self.dense_h_to_4h = torch.nn.Linear(
            hidden_size,
            hidden_size * 4,
            bias=self.add_bias
        )

        def swiglu(x):
            x = torch.chunk(x, 2, dim=-1)
            return torch.nn.functional.silu(x[0]) * x[1]

        self.activation_func = swiglu

        # Project back to h.
        self.dense_4h_to_h = torch.nn.Linear(
            hidden_size * 2,
            hidden_size,
            bias=self.add_bias
        )

    def forward(self, hidden_states):
        # [s, b, 4hp]
        intermediate_parallel = self.dense_h_to_4h(hidden_states)
        intermediate_parallel = self.activation_func(intermediate_parallel)
        # [s, b, h]
        output = self.dense_4h_to_h(intermediate_parallel)
        return output

class MOE(torch.nn.Module):
    def __init__(self,dim = 512):
        """
            from:https://github.com/lucidrains/st-moe-pytorch
        """
        super(MOE, self).__init__()
        self.moe = MoE(
            dim=dim,  # MoE模型的维度
            num_experts=16,  # 专家数量，增加此值可以在不增加计算量的情况下增加模型的参数
            gating_top_n=2,  # 默认选择前2个专家，但也可以更多（论文中测试了3个，但使用了较低的阈值）
            threshold_train=0.2,  # 训练时，决定一个token是否被路由到第二个及以后专家的阈值，对于2个专家路由，0.2是最优的，对于3个显然应该更低
            threshold_eval=0.2,  # 评估时的阈值，与train时的意义相同
            capacity_factor_train=1.25,  # 每个批次的专家有固定的容量。我们需要一些额外的容量以防路由不完全平衡。
            capacity_factor_eval=2.,  # 评估时的容量因子，capacity_factor_* 的值应设置为 >=1
            balance_loss_coef=1e-2,  # 辅助专家平衡损失的乘数
            router_z_loss_coef=1e-3,  # 路由z损失的权重
        )

        self.moe_block = SparseMoEBlock(
            self.moe,
            add_ff_before=True,
            add_ff_after=True
        )
        self.norm = torch.nn.RMSNorm(dim)
        self.moe_linear = torch.nn.Linear(dim,dim,bias=False)
        self.activity_layer = Swiglu(hidden_size = dim)

    def forward(self, x):
        x = self.norm(x)
        enc_out = self.moe_block(x)[0]
        enc_out = self.activity_layer(enc_out)#torch.nn.functional.gelu(enc_out)
        enc_out = self.moe_linear(enc_out)
        return enc_out
