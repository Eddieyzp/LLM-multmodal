import torch
import numpy as np
import cv2

from torchvision.datasets import MNIST
dataset = MNIST(root = "./dataset",train = True,download = True)
mnist = dataset.data
mnist = np.expand_dims(mnist,axis=1)

labels = dataset.targets


# np.random.seed(29);np.random.shuffle(mnist)
# np.random.seed(29);np.random.shuffle(labels)

class SamplerDataset(torch.utils.data.Dataset):
    def __init__(self, image_list = mnist,label_list = labels):
        super().__init__()

        #初始化函数，传入数据和标签列表
        self.image_list = image_list
        self.label_list = label_list

    def __getitem__(self, index):
        #根据索引获取数据样本和标签
        img = self.image_list[index]/255.
        img = torch.from_numpy(img).float()

        lab = torch.tensor(self.label_list[index]).long()

        return img,lab

    def __len__(self):
        #返回数据集大小
        return len(self.label_list)

if __name__ == '__main__':
        dataset  = SamplerDataset()

        # 创建DataLoader对象并进行批量处理
        batch_size = 12  # 每次取出10个样本作为一次训练的输入
        num_workers = 0  # 使用4个进程进行数据加载,在window系统中需要在main这个特殊语句下执行
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)

        # 使用DataLoader进行迭代，获取每个批次的数据样本和标签
        for batch_sample, batch_label in dataloader:
            print("Batch size:", batch_sample.size())  # 打印批次大小
            print("Batch label:",batch_label.shape)
            print("----------------")