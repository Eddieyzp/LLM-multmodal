import tokenizer
import math
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
import config
import matplotlib.pyplot as plt
device = "cpu"
model = tokenizer.Tokenizer(config=config.Config())

save_path = "./saver/ViLT_generator.pth"
model.load_state_dict(torch.load(save_path),strict=False)

import get_data_emotion
train_dataset = get_data_emotion.MNIST()

img, inp_tok,tgt_tok = train_dataset[929]

plt.imshow(img.permute(1, 2, 0))
plt.show()

image = torch.unsqueeze(img,0)
decoded, result_dict = model(image)
image_decoded = decoded[0].permute(1, 2, 0).detach().numpy()
plt.imshow(image_decoded)
plt.show()

