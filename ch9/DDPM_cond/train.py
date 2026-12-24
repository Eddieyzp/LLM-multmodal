import torch
import get_dataset
import cv2
from tqdm import tqdm
import ddpm

batch_size = 48
dataloader = torch.utils.data.DataLoader(get_dataset.SamplerDataset(), batch_size=batch_size)

# img,lab = next(iter(dataloader))
# img = (img.numpy())[0][0]
# print(img.shape)
#
# print(img[:5][:5])
# cv2.imshow("1",img)
# cv2.waitKey(0)
import unet
device = "cuda" if torch.cuda.is_available() else "cpu"
model = unet.Unet(dim=28,dim_mults=[1,2,4]).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr = 2e-4)


epochs = 16
timesteps = 200
save_path = "./saver/ddpm_saver.pth"
model.load_state_dict(torch.load(save_path),strict=False)
for epoch in range(epochs):
    pbar = tqdm(dataloader, total=len(dataloader))
    # 使用DataLoader进行迭代，获取每个批次的数据样本和标签
    for batch_sample, batch_label in pbar:
        optimizer.zero_grad()
        batch_size = batch_sample.size()[0]
        batch = batch_sample.to(device)
        batch_label = batch_label.to(device)

        optimizer.zero_grad()
        t = torch.randint(0, timesteps, (batch_size,), device=device).long()

        loss = ddpm.p_losses(model, batch, t,label=batch_label, loss_type="huber")


        loss.backward()
        optimizer.step()
        pbar.set_description(f"epoch:{epoch + 1}, train_loss:{loss.item():.5f}")

    torch.save(model.state_dict(), save_path)



