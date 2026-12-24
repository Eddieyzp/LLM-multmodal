import torch
from 第五章 import baseMOE
from tqdm import tqdm

class Classifier(torch.nn.Module):
    def __init__(self):
        super(Classifier, self).__init__()
        self.embedding_layer = torch.nn.Embedding(3120, 312)
        self.encoder = torch.nn.ModuleList([baseMOE.SparseMoE(312,4,2) for _ in range(3)])
        self.logits = torch.nn.Linear(14976, 2)

    def forward(self, x):
        embedding = self.embedding_layer(x)

        for layer in self.encoder:
            embedding = layer(embedding)

        embedding = torch.nn.Flatten()(embedding)
        logits = self.logits(embedding)
        return logits

from torch.utils.data import DataLoader
import get_dataset
BATCH_SIZE = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model = Classifier().to(DEVICE)

train_dataset = get_dataset.TextSamplerDataset(get_dataset.token_list, get_dataset.label_list)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1200, eta_min=2e-5, last_epoch=-1)
criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)

# 假设验证数据集已经准备好
val_dataset = get_dataset.TextSamplerDataset(get_dataset.val_token_list, get_dataset.val_label_list)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

for epoch in range(12):
    # 训练阶段
    model.train()
    pbar = tqdm(train_loader, total=len(train_loader))
    for token_inp, label_inp in pbar:
        token_inp = token_inp.to(DEVICE)
        label_inp = label_inp.to(DEVICE).long()

        logits = model(token_inp)
        loss = criterion(logits, label_inp)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        lr_scheduler.step()  # 执行优化器
        pbar.set_description(f"epoch:{epoch + 1}, train_loss:{loss.item():.5f}, lr:{lr_scheduler.get_last_lr()[0] * 1000:.5f}")

    # 验证阶段
    model.eval()
    total_val_loss = 0
    correct = 0
    with torch.no_grad():
        for token_inp, label_inp in val_loader:
            token_inp = token_inp.to(DEVICE)
            label_inp = label_inp.to(DEVICE).long()

            logits = model(token_inp)
            loss = criterion(logits, label_inp)
            total_val_loss += loss.item()

            # 计算准确率
            _, predicted = torch.max(logits, 1)
            correct += (predicted == label_inp).sum().item()

    avg_val_loss = total_val_loss / len(val_loader)
    val_accuracy = correct / len(val_dataset)

    print(f'Epoch {epoch + 1}, Validation Loss: {avg_val_loss:.5f}, Validation Accuracy: {val_accuracy:.5f}')

