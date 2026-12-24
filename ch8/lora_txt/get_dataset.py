import torch,json
from transformers import AutoModelForCausalLM
from tqdm import tqdm

from 第八章.deepseek_vl2.models import DeepseekVLV2Processor, DeepseekVLV2ForCausalLM
from 第八章.deepseek_vl2.utils.io import load_pil_images

# specify the path to the model
model_path = "deepseek-ai/deepseek-vl2-tiny"
vl_chat_processor = DeepseekVLV2Processor.from_pretrained(model_path)
tokenizer = vl_chat_processor.tokenizer

file_path = "../lora_dataset/AdvertiseGen/train_small.json"
conversations = []
with open(file_path, 'r', encoding='utf-8') as file:
    for line in file:
        # 尝试解析每一行作为独立的JSON对象
        data = json.loads(line)
        content = data['content']
        summary = data['summary']
        if len(content) < 144 and len(summary) < 144:
            conversation = {"role": "<|User|>", "content": content}, {"role": "<|Assistant|>", "content": summary + "<｜end▁of▁sentence｜>"}
            conversations.append(conversation)

class DataCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.padding_value = self.pad_token_id = tokenizer.eos_token_id
        self.bos_token_id=tokenizer.bos_token_id
        self.eos_token_id=tokenizer.eos_token_id
        print(self.padding_value,self.bos_token_id,self.eos_token_id)

    def __call__(self, instances):

        input_ids ,labels = tuple([instance[key] for instance in instances] for key in ("input_ids", "labels"))
        # input_ids = []
        # labels = []
        # for instance in instances:
        #     input_id = instance["input_ids"][:self.max_length]
        #     label = instance["labels"][:self.max_length]
        #     input_ids.append(input_id); labels.append(label)

        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=self.padding_value)
        labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)
        attention_mask = input_ids.ne(self.padding_value)

        return input_ids, attention_mask, labels

import torch
from torch.utils.data import Dataset
class LoraDataset(Dataset):
    def __init__(self, conversations):
        super(LoraDataset, self).__init__()
        self.conversations = conversations

    def __len__(self):
        return len(self.conversations)

    def __getitem__(self, idx):
        conversation = self.conversations[idx]

        pil_images = load_pil_images(conversation)
        prepare_inputs = vl_chat_processor(
            conversations=conversation,
            images=pil_images,
            force_batchify=True,
            system_prompt=""
        )

        input_ids = prepare_inputs.input_ids
        labels = prepare_inputs.labels

        return dict(input_ids=input_ids[0], labels=labels[0])


if __name__ == '__main__':
    input_ids,labels = LoraDataset(conversations).__getitem__(0)
    print(input_ids)
    print("--------------")
    print(labels)
