from torch.utils.data import Dataset
from torchvision.transforms.v2 import PILToTensor, Compose
import torchvision
from tqdm import tqdm
import torch
import random
from 第九章.MultiModal_MultiModal_V1 import tokenizer

tokenizer_emo = tokenizer.Tokenizer()
print(tokenizer_emo.vocab_size())


sample_texts = [
"这个数字或许是：",
"此数字可能等于：",
"该数字可能表示：",
"这个数字可能意味着：",
"或许这个数字是：",
"这个数字有可能为：",
"此数字可能是：",
"该数字或许代表：",
"这个数字的概率是：",
"这个数字或许显示：",
"此数字可能暗示：",
"这个数字可能相当于：",
"该数字可能是这样的：",
"这个数字可能预示：",
"这个数字有可能等于：",
"这个数字或许就是：",
"此数字可能表明：",
"这个数字可能对应：",
"或许这个数字代表：",
"这个数字可能是其中之一：",
"这个数字可能指出：",
"该数字或许意味着：",
"这个数字可能象征着：",
"这个数字有可能为下列之一：",
"这个数字可能代表某种：",
"此数字可能关联：",
"这个数字可能显示某种：",
"这个数字或许揭示了：",
"该数字可能隐含：",
"这个数字可能是某个：",
"这个数字可能表明了一个：",
"或许这个数字等同于：",
"这个数字可能对应着：",
"此数字可能反映了：",
"这个数字可能提示：",
"这个数字有可能指向：",
"这个数字可能属于：",
"该数字或许说明了：",
"这个数字可能是一个：",
"这个数字可能代表了：",
"此数字可能揭示了某种：",
"这个数字可能暗含：",
"这个数字或许指向：",
"该数字可能表达了：",
"这个数字可能是关于：",
"这个数字可能对应至：",
"或许这个数字关联：",
"这个数字可能象征：",
"此数字可能意味着某种：",
"这个数字可能表明了一个事实：",
"这个数字有可能等同于：",
"这个数字可能是一个信号：",
"该数字或许代表了某种：",
"这个数字可能暗示了：",
"这个数字可能反映了：",
"此数字可能指向了：",
"这个数字可能揭示了：",
"这个数字或许是一个线索：",
"该数字可能表示了：",
"这个数字可能是某个值：",
"这个数字可能对应某种：",
"或许这个数字暗示：",
"这个数字可能代表了某个：",
"此数字可能意味着一个：",
"这个数字可能显示了一个：",
"这个数字有可能代表了：",
"这个数字可能是一个标志：",
"该数字或许表明了：",
"这个数字可能对应了：",
"这个数字可能隐含了：",
"此数字可能是一个指示：",
"这个数字或许等于：",
"这个数字可能揭示了某种信息：",
"该数字可能表示某种状态：",
"这个数字可能是某个数量：",
"或许这个数字对应：",
"这个数字可能代表了一个：",
"此数字可能意味着某种程度：",
"这个数字可能显示了一个结果：",
"这个数字有可能表示：",
"这个数字可能是一个编码：",
"该数字或许揭示了：",
"这个数字可能对应某种情况：",
"这个数字可能代表了某种：",
"此数字可能意味着一个事实：",
"这个数字可能隐藏了：",
"或许这个数字等于某个：",
"这个数字可能是一个信号表示：",
"该数字可能反映了某种：",
"这个数字可能是关于某个：",
"这个数字可能对应了某种：",
"此数字或许代表了：",
"这个数字可能意味着一个特定的：",
"该数字可能显示了一个重要的：",
"这个数字有可能代表了某种：",
"这个数字可能是一个关键的："
]

# 手写数字
class MNIST(Dataset):
    def __init__(self, is_train=True):
        super().__init__()
        self.ds = torchvision.datasets.MNIST('../../dataset/mnist/', train=is_train, download=True)
        self.img_convert = Compose([
            PILToTensor(),
        ])

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, index):
        img, label = self.ds[index]

        #text = f"现在的数字是：{label}#"
        text = random.sample(sample_texts,1)[0][-10:]
        text = text + str(label) + "#"

        full_tok = tokenizer_emo.encode(text)[-12:]
        full_tok = full_tok + [1] * (12 - len(full_tok))

        inp_tok = full_tok[:-1]
        tgt_tok = full_tok[1:]

        inp_tok = torch.tensor(inp_tok)
        tgt_tok = torch.tensor(tgt_tok)

        """
        torch.Size([1, 28, 28])
        """
        return self.img_convert(img) / 255.0, inp_tok,tgt_tok





if __name__ == '__main__':
    import matplotlib.pyplot as plt

    ds = MNIST()
    img, inp_tok,tgt_tok = ds[12]
    print(img.shape)
    print(len(inp_tok))
    # plt.imshow(img.permute(1, 2, 0))
    # plt.show()

    import timm
    image = torch.randn(size=(2,1,28,28))
    patch_embedding = timm.layers.PatchEmbed(28,patch_size=7,in_chans = 1,embed_dim=384)
    image_emb = patch_embedding(image)
    print(image_emb.shape)