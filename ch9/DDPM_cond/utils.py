import torch,inspect
import numpy as np

def exists(x):
    return x is not None

# 有val时返回val，val为None时返回d
def default(val, d):
    if exists(val):
        return val
    return d() if inspect.isfunction(d) else d

def exists(x):
    return x is not None

# 有val时返回val，val为None时返回d
def default(val, d):
    if exists(val):
        return val
    return d() if inspect.isfunction(d) else d

# 残差模块，将输入加到输出上
class Residual(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        return self.fn(x, *args, **kwargs) + x

# 上采样（反卷积）
def Upsample(dim):
    return torch.nn.ConvTranspose2d(dim, dim, 3, 1, 1)

# 下采样
def Downsample(dim):
    return torch.nn.Conv2d(dim, dim, 3, 1, 1)

def linear_beta_schedule(timesteps = 1000):
    beta_start = 0.0001
    beta_end = 0.02
    return torch.linspace(beta_start, beta_end, timesteps)

def extract(a, t, x_shape):
    batch_size = t.shape[0]
    out = a.gather(-1, t.cpu())
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)


