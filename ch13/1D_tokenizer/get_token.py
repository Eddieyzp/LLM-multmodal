import tokenizer
import torch
import config
device = "cuda"
tokenizer = tokenizer.Tokenizer(config=config.Config())

save_path = "./saver/ViLT_generator.pth"
tokenizer.load_state_dict(torch.load(save_path),strict=False)

import get_data_emotion
train_dataset = get_data_emotion.MNIST()

img, inp_tok,tgt_tok = train_dataset[929]
image = torch.unsqueeze(img,0)

image = torch.unsqueeze(img,0)
quantized, indices,commit_loss = tokenizer.encode(image)
imaged = tokenizer.decoder(quantized)
print(imaged[0,0,0,:7])

quantized = tokenizer.vq.get_output_from_indices(indices)
imaged = tokenizer.decoder(quantized)
print(imaged[0,0,0,:7])

quantized = tokenizer.vq.get_codes_from_indices(indices)
imaged = tokenizer.decoder(quantized)
image_decoded = imaged[0].permute(1, 2, 0).detach().numpy()
import matplotlib.pyplot as plt
plt.imshow(image_decoded)
plt.show()

