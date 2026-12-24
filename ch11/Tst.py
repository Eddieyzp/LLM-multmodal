#这里定一个规则，true的部分，全部被mask掉
#causal_mask = torch.ones((5, 5), dtype=torch.bool).triu(3)
#print(causal_mask)

import torch
q = torch.tensor([[1,1,1,0,0],[1,1,0,0,0]])
k = torch.rand(size=(2,7,12))

# 构建padding mask矩阵
pad_mask = q.eq(0).unsqueeze(-1).repeat(1, 1, 7) # 逻辑矩阵pad_mask：将填充位置标记为True，其他位置标记为False [batch_size, seq_len]

print(pad_mask)

