import torch


# 定义一个专家模型，它是一个简单的全连接网络
class Expert(torch.nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_embd, 4 * n_embd),  # 线性层，将维度扩大4倍
            torch.nn.ReLU(),  # ReLU激活函数
            torch.nn.Linear(4 * n_embd, n_embd),  # 线性层，恢复原始维度
            torch.nn.Dropout(0.1),  # Dropout层，防止过拟合
        )

    def forward(self, x):
        return self.net(x)  # 前向传播


# 定义一个Top-K路由器，用于选择前K个最佳专家
class TopkRouter(torch.nn.Module):
    def __init__(self, n_embed, num_experts, top_k):
        super(TopkRouter, self).__init__()
        self.top_k = top_k  # 选择前K个专家
        self.linear = torch.nn.Linear(n_embed, num_experts)  # 线性层，输出为专家数量

    def forward(self, mh_output):
        logits = self.linear(mh_output)  # 通过线性层得到每个专家的得分
        # 选择得分最高的前K个专家及其索引
        top_k_logits, indices = logits.topk(self.top_k, dim=-1)
        # 创建一个与logits形状相同且全为-inf的张量
        zeros = torch.full_like(logits, float('-inf'))
        # 将前K个专家的得分填充到zeros中对应的位置
        sparse_logits = zeros.scatter(-1, indices, top_k_logits)
        # 对sparse_logits进行softmax操作，使得得分转化为概率分布
        router_output = torch.nn.functional.softmax(sparse_logits, dim=-1)
        return router_output, indices  # 返回专家的概率分布和索引


class NoisyTopkRouter(torch.nn.Module):
    def __init__(self, n_embed, num_experts, top_k):
        super(NoisyTopkRouter, self).__init__()
        self.top_k = top_k
        self.topkroute_linear = torch.nn.Linear(n_embed, num_experts)
        # add noise
        self.noise_linear = torch.nn.Linear(n_embed, num_experts)

    def forward(self, mh_output):
        # mh_ouput is the output tensor from multihead self attention block
        logits = self.topkroute_linear(mh_output)

        # Noise logits
        noise_logits = self.noise_linear(mh_output)

        # Adding scaled unit gaussian noise to the logits
        noise = torch.randn_like(logits) * torch.nn.functional.softplus(noise_logits)
        noisy_logits = logits + noise

        top_k_logits, indices = noisy_logits.topk(self.top_k, dim=-1)
        zeros = torch.full_like(noisy_logits, float('-inf'))
        sparse_logits = zeros.scatter(-1, indices, top_k_logits)
        router_output = torch.nn.functional.softmax(sparse_logits, dim=-1)
        return router_output, indices


# 定义一个稀疏的混合专家（MoE）模型
class SparseMoE(torch.nn.Module):
    def __init__(self, n_embed, num_experts, top_k):
        super(SparseMoE, self).__init__()
        self.router = NoisyTopkRouter(n_embed, num_experts, top_k)  # 路由器，用于选择专家
        # 创建一个专家列表，每个专家都是一个Expert实例
        self.experts = torch.nn.ModuleList([Expert(n_embed) for _ in range(num_experts)])
        self.top_k = top_k  # 选择前K个专家

    def forward(self, x):
        # 通过路由器得到专家的概率分布和索引
        gating_output, indices = self.router(x)
        final_output = torch.zeros_like(x)  # 初始化最终输出为与输入形状相同的全零张量

        # 将输入和路由器的输出展平，以便后续处理
        flat_x = x.view(-1, x.size(-1))
        flat_gating_output = gating_output.view(-1, gating_output.size(-1))

        # 遍历每个专家，根据其概率分布对输入进行处理
        for i, expert in enumerate(self.experts):
            # 找出当前专家是前K个专家的token
            expert_mask = (indices == i).any(dim=-1)
            flat_mask = expert_mask.view(-1)  # 展平操作
            # 如果当前专家对至少一个token是前K个专家之一
            if flat_mask.any():
                # 选出这些token的输入
                expert_input = flat_x[flat_mask]
                # 将这些token输入给当前专家进行处理
                expert_output = expert(expert_input)
                # 获取当前专家对这些token的概率分布
                gating_scores = flat_gating_output[flat_mask, i].unsqueeze(1)
                # 根据概率分布对专家的输出进行加权
                weighted_output = expert_output * gating_scores
                # 将加权后的输出累加到最终输出中对应的位置
                final_output[expert_mask] += weighted_output.squeeze(1)

        return final_output  # 返回最终输出


if __name__ == '__main__':
    embedding = torch.randn(size=(2,48,312))
    moe = SparseMoE(312,4,2)
    output = moe(embedding)
    print(output.shape)
