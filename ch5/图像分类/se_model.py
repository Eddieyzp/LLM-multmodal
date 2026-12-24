import torch

class SEBlock(torch.nn.Module):
    def __init__(self, in_chnls, ratio):
        super(SEBlock, self).__init__()
        self.squeeze = torch.nn.AdaptiveAvgPool2d(1)
        self.compress = torch.nn.Conv2d(in_chnls, in_chnls // ratio, kernel_size=1, stride=1, padding=0)
        self.excitation = torch.nn.Conv2d(in_chnls // ratio, in_chnls, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        out = self.squeeze(x)
        out = self.compress(out)
        out = torch.nn.functional.silu(out)  # 使用正确的激活函数名称
        out = self.excitation(out)
        out = torch.sigmoid(out)  # 使用 torch.sigmoid 而不是 torch.nn.functional.sigmoid

        # 将 out 缩放到与输入 x 相同的形状
        return x * out


class MnistModel(torch.nn.Module):
    def __init__(self):
        super(MnistModel, self).__init__()
        self.conv = torch.nn.Conv2d(1, 3, kernel_size=3, stride=1, padding=1)
        self.senet = SEBlock(in_chnls=3, ratio=1)
        self.logits_layer = torch.nn.Linear(2352,10)
    def forward(self, x):
        image = self.conv(x)
        image = self.senet(image)
        image = torch.nn.Flatten()(image)
        logits = self.logits_layer(image)
        return logits

if __name__ == '__main__':
    image = torch.randn(size=(2,1,28,28))
    model = MnistModel()
    output = model(image)




