import torch
import ddim
import cv2
import unet

#导入的依旧是一个unet模型
device = "cuda" if torch.cuda.is_available() else "cpu"
model = unet.Unet(dim=28,dim_mults=[1,2,4]).to(device)

#加载unet模型存档
save_path = "./saver/ddpm_saver.pth"
model.load_state_dict(torch.load(save_path))

# sample 25 images
bs = 25
#使用sample函数生成25个MNIST手写体图像
#samples = ddpm.sample(model, image_size=28, batch_size=bs, channels=1)
samples = ddim.sample(model=model, image_size=28, batch_size=bs, channels=1)

imgs = []
for i in range(bs):
    img = (samples[i].reshape(28, 28, 1))
    imgs.append(img)

#以矩阵的形式加载和展示图像
import numpy as np
blank_image = np.zeros((28*5, 28*5, 1)) + 1e-5
for i in range(5):
    for j in range(5):
        blank_image[i*28:(i+1)*28, j*28:(j+1)*28] = imgs[i*5+j]
cv2.imshow('Images', blank_image)
cv2.waitKey(0)
