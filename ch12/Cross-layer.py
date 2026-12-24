import torch,math

def bipartite_soft_matching(
        metric: torch.Tensor, r: int,
        class_token: bool = False, distill_token: bool = False,
    ):

    protected = 0
    if class_token:
        protected += 1
    if distill_token:
        protected += 1

    # 我们最多只能减少50%的令牌
    t = metric.shape[1]
    r = min(r, (t - protected) // 2)

    if r <= 0:
        return metric, metric

    with torch.no_grad():
        # 归一化相似度矩阵
        metric = metric / metric.norm(dim=-1, keepdim=True)
        a, b = metric[..., ::2, :], metric[..., 1::2, :]
        scores = a @ b.transpose(-1, -2)

        if class_token:
            scores[..., 0, :] = -math.inf
        if distill_token:
            scores[..., :, 0] = -math.inf

        # 找到匹配分数最高的令牌对
        node_max, node_idx = scores.max(dim=-1)
        edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]

        unm_idx = edge_idx[..., r:, :]  # 未合并的令牌
        src_idx = edge_idx[..., :r, :]  # 要合并的令牌
        dst_idx = node_idx[..., None].gather(dim=-2, index=src_idx)

        if class_token:
            # 确保类别令牌在开始位置
            unm_idx = unm_idx.sort(dim=1)[0]

    def merge(x: torch.Tensor, mode="mean") -> torch.Tensor:
        """
        合并操作，将指定的令牌合并。
        """
        src, dst = x[..., ::2, :], x[..., 1::2, :]
        n, t1, c = src.shape
        unm = src.gather(dim=-2, index=unm_idx.expand(n, t1 - r, c))
        src = src.gather(dim=-2, index=src_idx.expand(n, r, c))
        dst = dst.scatter_reduce(-2, dst_idx.expand(n, r, c), src, reduce=mode)

        if distill_token:
            return torch.cat([unm[:, :1], dst[:, :1], unm[:, 1:], dst[:, 1:]], dim=1)
        else:
            return torch.cat([unm, dst], dim=1)

    def unmerge(x: torch.Tensor) -> torch.Tensor:
        """
        取消合并操作，恢复原始令牌。
        """
        unm_len = unm_idx.shape[1]
        unm, dst = x[..., :unm_len, :], x[..., unm_len:, :]
        n, _, c = unm.shape

        src = dst.gather(dim=-2, index=dst_idx.expand(n, r, c))

        out = torch.zeros(n, metric.shape[1], c, device=x.device, dtype=x.dtype)

        out[..., 1::2, :] = dst
        out.scatter_(dim=-2, index=(2 * unm_idx).expand(n, unm_len, c), src=unm)
        out.scatter_(dim=-2, index=(2 * src_idx).expand(n, r, c), src=src)

        return out

    return merge, unmerge

if __name__ == '__main__':

    # 创建一个随机embedding张量，用于模拟token被torch.Embedding类计算的结果
    embedding = torch.randn(size=(2, 48, 312))

    # 调用bipartite_soft_matching函数，指定要移除的令牌数量r为18，不包含类别令牌
    merge, unmerge = bipartite_soft_matching(embedding, 18, class_token=False)

    # 使用merge函数处理embedding
    hidden_states = merge(embedding)

    # 打印处理后的hidden_states的形状
    print(hidden_states.shape)  # 结果：torch.Size([2, 30, 312])，其中30 = 48 - 18
