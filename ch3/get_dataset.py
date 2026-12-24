from tqdm import tqdm
pinyin_list = [];hanzi_list = []
vocab = set()

max_length = 64

with open("zh.tsv", errors="ignore", encoding="UTF-8") as f:
    context = f.readlines()
    for line in context:
        line = line.strip().split("	")
        pinyin = line[1].split(" ");hanzi = line[2].split(" ")
        for _pinyin, _hanzi in zip(pinyin, hanzi):
            vocab.add(_pinyin);            vocab.add(_hanzi);

        pinyin = pinyin + ["PAD"] * (max_length - len(pinyin))
        hanzi = hanzi + ["PAD"] * (max_length - len(hanzi))
        if len(pinyin) <= max_length:
            pinyin_list.append(pinyin);hanzi_list.append(hanzi)

vocab = ["PAD"] + list(sorted(vocab))
vocab_size = len(vocab)


def get_dataset():
    pinyin_tokens_ids = [ ]
    hanzi_tokens_ids = [ ]

    for pinyin,hanzi in zip(tqdm(pinyin_list),hanzi_list):
        pinyin_tokens_ids.append([vocab.index(char) for char in pinyin])
        hanzi_tokens_ids.append([vocab.index(char) for char in hanzi])
    return pinyin_tokens_ids,hanzi_tokens_ids
import torch
class TextSamplerDataset(torch.utils.data.Dataset):
    def __init__(self, pinyin_tokens_ids, hanzi_tokens_ids):
        super().__init__()
        self.pinyin_tokens_ids = pinyin_tokens_ids
        self.hanzi_tokens_ids = hanzi_tokens_ids

    def __getitem__(self, index):
        return torch.tensor(self.pinyin_tokens_ids[index]),torch.tensor(self.hanzi_tokens_ids[index])

    def __len__(self):
        return len(self.pinyin_tokens_ids)


