
import tokenizer
import math
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
import config

device = "cuda"
model = tokenizer.Tokenizer(config=config.Config())
model.to(device)
save_path = "./saver/ViLT_generator.pth"
#model.load_state_dict(torch.load(save_path),strict=False)

BATCH_SIZE = 192
seq_len = 49
import get_data_emotion
#import get_data_emotion_2 as get_data_emotion
train_dataset = get_data_emotion.MNIST()
train_loader = (DataLoader(train_dataset, batch_size=BATCH_SIZE,shuffle=True))

optimizer = torch.optim.AdamW(model.parameters(), lr = 2e-5)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max = 1200,eta_min=2e-7,last_epoch=-1)

for epoch in range(12):
    pbar = tqdm(train_loader,total=len(train_loader))
    for inputs,token_inp,token_tgt in pbar:
        inputs = inputs.to(device)
        token_inp = token_inp.to(device)

        imaged,commit_loss = model(inputs)
        mse_loss = torch.nn.functional.mse_loss(inputs, imaged, reduction="mean")
        autoencoder_loss = mse_loss + commit_loss

        optimizer.zero_grad()
        autoencoder_loss.backward()
        optimizer.step()
        lr_scheduler.step()  # 执行优化器
        pbar.set_description(f"epoch:{epoch +1}, train_loss:{autoencoder_loss.item():.5f}, lr:{lr_scheduler.get_last_lr()[0]*1000:.5f}")
    if (epoch + 1)%3 == 0:
        torch.save(model.state_dict(), save_path)
torch.save(model.state_dict(), save_path)