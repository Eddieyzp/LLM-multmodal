import json

file_path = "../lora_dataset/AdvertiseGen/train.json"

with open(file_path, 'r', encoding='utf-8') as file:
    data_list = []
    for line in file:
        # 尝试解析每一行作为独立的JSON对象
        data = json.loads(line)
        print(data)

import json
def data_collector(file_path = "../lora_dataset/AdvertiseGen/train.json"):
    conversations = []

    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            # 尝试解析每一行作为独立的JSON对象
            data = json.loads(line)
            content = data['content']
            summary = data['summary']
            conversation = {"role": "<|User|>", "content": content}, {"role": "<|Assistant|>", "content": summary}
            print(conversation)
            conversations.append(conversation)
    return conversations
