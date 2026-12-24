

import math
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader

import model
device = "cuda"
model = model.ViderClassificationModel_V1(device=device)

model.to(device)
save_path = "./saver/video_classic.pth"
#model.load_state_dict(torch.load(save_path),strict=False)

BATCH_SIZE = 12
if __name__ == '__main__':

    import get_data
    train_dataset = get_data.TrainDataset()
    train_loader = (DataLoader(train_dataset, batch_size=BATCH_SIZE,shuffle=True,num_workers=3))

    test_dataset = get_data.TestDataset()
    test_loader = (DataLoader(test_dataset, batch_size=BATCH_SIZE,shuffle=True))

    optimizer = torch.optim.AdamW(model.parameters(), lr = 2e-5)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max = 1200,eta_min=2e-7,last_epoch=-1)
    criterion = torch.nn.CrossEntropyLoss()

    for epoch in range(128):
        model.train()
        pbar = tqdm(train_loader,total=len(train_loader))
        for frames_stack,label in pbar:
            frames_stack = frames_stack.to(device)
            label = label.to(device)
            logits = model(frames_stack)
            loss = criterion(logits,label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            lr_scheduler.step()  # 执行优化器

            _, predicted = torch.max(logits.detach(), 1)  # 获取预测结果
            total = label.size(0)  # 获取当前批次的总样本数
            correct = (predicted == label).sum().item()  # 累加正确预测的样本数
            accuracy = 100 * correct / total  # 计算正确率

            pbar.set_description(f"epoch:{epoch + 1}, train_loss:{loss.item():.5f}, lr:{lr_scheduler.get_last_lr()[0] * 1000:.5f}, accuracy:{accuracy:.2f}%")

        if (epoch + 1)%2 == 0:
            torch.save(model.state_dict(), save_path)
            # 训练循环结束后的测试代码
            model.eval()  # 将模型设置为评估模式
            total_test = 0  # 测试集总样本数
            correct_test = 0  # 测试集正确预测样本数

            with torch.no_grad():  # 不需要计算梯度，节省内存和计算资源
                pbar_test = tqdm(test_loader, total=len(test_loader))
                for frames_stack, label in pbar_test:
                    frames_stack = frames_stack.to(device)
                    label = label.to(device)
                    logits = model(frames_stack)
                    _, predicted = torch.max(logits, 1)  # 获取预测结果
                    total_test += label.size(0)  # 累加测试集的总样本数
                    correct_test += (predicted == label).sum().item()  # 累加测试集正确预测的样本数
            accuracy_test = 100 * correct_test / total_test  # 计算测试集的正确率
            pbar_test.set_description(f"Test Accuracy: {accuracy_test:.2f}%")

            # 输出最终测试准确率
            print(f"Final Test Accuracy: {accuracy_test:.2f}%")


