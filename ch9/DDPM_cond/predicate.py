import torch
import ddpm
import cv2
import unet

device = "cuda" if torch.cuda.is_available() else "cpu"
model = unet.Unet(dim=28,dim_mults=[1,2,4]).to(device)


save_path = "./saver/ddpm_saver.pth"
model.load_state_dict(torch.load(save_path))

# sample 25 images
bs = 25
label = [0,1,2,3,4,
         0,1,2,3,4,
         0,1,2,3,4,
         0,1,2,3,4,
         0,1,2,3,4]

samples = ddpm.sample(model, image_size=28, batch_size=bs, channels=1,label=label)

imgs = []
for i in range(bs):
    img = (samples[-1][i].reshape(28, 28, 1))
    imgs.append(img)

import numpy as np
blank_image = np.zeros((28*5, 28*5, 1)) + 1e-5
for i in range(5):
    for j in range(5):
        blank_image[i*28:(i+1)*28, j*28:(j+1)*28] = imgs[i*5+j]
cv2.imshow('Images', blank_image)
cv2.waitKey(0)
