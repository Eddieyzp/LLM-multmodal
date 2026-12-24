
from model import ViLT
import math
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader

device = "cuda"
model = ViLT()
model.to(device)
save_path = "./saver/ViLT_generator.pth"
#model.load_state_dict(torch.load(save_path),strict=False)

BATCH_SIZE = 640
seq_len = 49
import get_data_emotion
#import get_data_emotion_2 as get_data_emotion
train_dataset = get_data_emotion.MNIST()
train_loader = (DataLoader(train_dataset, batch_size=BATCH_SIZE,shuffle=True))

optimizer = torch.optim.AdamW(model.parameters(), lr = 2e-4)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max = 1200,eta_min=2e-5,last_epoch=-1)
criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)

for epoch in range(12):
    pbar = tqdm(train_loader,total=len(train_loader))
    for image,token_inp,token_tgt in pbar:
        image = image.to(device)
        token_inp = token_inp.to(device)

        token_tgt_pad = torch.ones(size=(token_inp.shape[0],16),dtype=torch.int) * -100
        token_tgt = torch.concat((token_tgt_pad,token_tgt),dim=-1)
        token_tgt = token_tgt.to(device)
        logits = model(image,token_inp)

        loss = criterion(logits.view(-1, logits.size(-1)), token_tgt.view(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        lr_scheduler.step()  # 执行优化器
        pbar.set_description(f"epoch:{epoch +1}, train_loss:{loss.item():.5f}, lr:{lr_scheduler.get_last_lr()[0]*1000:.5f}")
    if (epoch + 1) % 7 == 0:
        torch.save(model.state_dict(), save_path)
torch.save(model.state_dict(), save_path)