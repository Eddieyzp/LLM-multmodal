import numpy as np
from tqdm import tqdm
import torch

import tokenizer
tokenizer_emo = tokenizer.Tokenizer(model_path="../../dataset/vocab/my_model.model")

print(tokenizer_emo.vocab_size())
max_length = 48


token_list = []
label_list = []
with open("../../dataset/ChnSentiCorp.txt","r",encoding="utf-8") as f:
    for line in f:
        result = line.strip().split(",")
        label = int(result[0])
        text = result[1]

        token = tokenizer_emo.encode(text)
        token = token[:max_length] + [0] * (max_length - len(token))

        token_list.append(token)
        label_list.append(label)

token_list = np.array(token_list)
label_list = np.array(label_list)

np.random.seed(100);np.random.shuffle(token_list)
np.random.seed(100);np.random.shuffle(label_list)

val_token_list = token_list[:320];val_label_list = label_list[:320]
token_list = token_list[320:];label_list = label_list[320:]

class TextSamplerDataset(torch.utils.data.Dataset):
    def __init__(self, token_list = token_list, label_list = label_list):
        super().__init__()
        self.token_list = token_list
        self.label_list = label_list

    def __getitem__(self, index):
        token = self.token_list[index]
        label = self.label_list[index]
        return token,label

    def __len__(self):
        return len(self.label_list)








