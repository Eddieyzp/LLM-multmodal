import torch
from transformers import AutoModelForCausalLM
from tqdm import tqdm

from 第八章.deepseek_vl2.models import DeepseekVLV2Processor, DeepseekVLV2ForCausalLM
# specify the path to the model
#model_path = "C:/Users/xiaohua/.cache/huggingface/hub/models--deepseek-ai--deepseek-vl2-tiny/snapshots/66c54660eae7e90c9ba259bfdf92d07d6e3ce8aa"
model_path = "deepseek-ai/deepseek-vl2-tiny"
vl_chat_processor: DeepseekVLV2Processor = DeepseekVLV2Processor.from_pretrained(model_path)
tokenizer = vl_chat_processor.tokenizer

from peft import LoraConfig,TaskType,get_peft_model
peft_config  = LoraConfig(
    task_type=TaskType.CAUSAL_LM,    # # 模型类型需要训练的模型层的名字，主要就是attention部分的层，不同的模型对应的层的名字不同，可以传入数组，也可以字符串，也可以正则表达式。
    target_modules = ["qkv","q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    inference_mode = False,  # False:训练模式 True:推理模式
    r = 8,  # Lora 秩
    lora_alpha = 32,  # Lora alaph，具体作用参见 Lora 原理
    lora_dropout = 0.1,  # Dropout 比例
)

with torch.no_grad():
    model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True)
    model = model.to(torch.bfloat16).cuda()

# 使用get_peft_model函数对模型进行Lora微调
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()


# 定义批次大小和学习率
BATCH_SIZE = 12
LEARNING_RATE = 2e-5

import get_dataset
from torch.utils.data import DataLoader, Dataset
train_dataset = get_dataset.LoraDataset(get_dataset.conversations)

collate_fn = get_dataset.DataCollator(tokenizer)
# 创建一个数据加载器对象，设定批次大小、是否打乱数据、以及数据的整合方式等
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,shuffle=True,collate_fn=collate_fn)

# 定义损失函数为交叉熵损失函数，忽略标签为-100的部分
loss_fun = torch.nn.CrossEntropyLoss(ignore_index=-100)
# 使用AdamW优化器，对模型参数进行优化，设定学习率等参数
optimizer = torch.optim.AdamW(model.parameters(), lr = LEARNING_RATE)
# 定义学习率调度器，使用余弦退火方式调整学习率，设定最大迭代次数、最小学习率等参数
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max = 2400,eta_min=2e-6,last_epoch=-1)

# 开始进行2个epoch的训练
for epoch in range(24):
    # 使用tqdm创建进度条
    pbar = tqdm(train_loader,total=len(train_loader))

    for inps,attn_mask,labs in pbar:
        inps = inps.cuda()
        attn_mask = attn_mask.cuda()
        labs = labs.cuda()
        output_dict = model(input_ids = inps,attention_mask = attn_mask,use_cache = False,labels=labs)
        loss = (output_dict["loss"])
        #logits = output_dict["logits"] #torch.Size([4, 18, 129280])

        loss.backward()  # 对损失值进行反向传播，计算模型参数的梯度
        optimizer.step()  # 使用优化器更新模型的参数
        lr_scheduler.step()  # 更新学习率
        # 设置进度条的描述，显示当前轮数、训练损失和学习率
        pbar.set_description(
            f"epoch:{epoch + 1}, train_loss:{loss.item():.5f}, lr:{lr_scheduler.get_last_lr()[0] * 1000:.5f}")

    # 保存训练好的模型参数
    model.save_pretrained("./lora_saver/lora_query_key_value")


