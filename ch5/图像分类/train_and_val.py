from torch.utils.data import DataLoader
from get_dataset import MNIST
import se_model
from tqdm import tqdm
import torch


DEVICE='cuda' if torch.cuda.is_available() else 'cpu' # 设备
BATCH_SIZE = 128

dataset=MNIST() # 数据集
model = se_model.MnistModel().to(DEVICE)
optimizer =torch.optim.AdamW(model.parameters(),lr=1e-5)   # 优化器
loss_fn = torch.nn.CrossEntropyLoss()

dataloader=DataLoader(dataset,batch_size=BATCH_SIZE,shuffle=True)    # 数据加载器
for epoch in range(36):
    pbar = tqdm(dataloader, total=len(dataloader))
    for imgs, labels in pbar:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)  # 将数据和标签移动到指定的设备上

        # 前向传播
        outputs = model(imgs)
        loss = loss_fn(outputs, labels)

        # 反向传播和优化
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播计算梯度
        optimizer.step()  # 更新模型参数

        # 更新进度条信息
        pbar.set_description(f"Epoch {epoch + 1}/{36}, Loss: {loss.item():.4f}")

model.eval()  # 设置模型为评估模式
val_dataset = MNIST(is_train=False)  # 验证数据集
val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)  # 验证数据加载器，通常不需要打乱

correct = 0  # 正确预测的计数
total = 0  # 总样本数

with torch.no_grad():  # 不需要计算梯度，节省内存和计算资源
    for imgs, labels in tqdm(val_dataloader, total=len(val_dataloader)):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)  # 将数据和标签移动到指定的设备上

        # 前向传播
        outputs = model(imgs)
        _, predicted = torch.max(outputs.data, 1)  # 得到预测结果

        # 计算准确率
        total += labels.size(0)  # 更新总样本数
        correct += (predicted == labels).sum().item()  # 更新正确预测的计数

# 计算并打印准确率
accuracy = 100 * correct / total
print(f'Validation Accuracy of the model on the test images: {accuracy:.2f}%')
