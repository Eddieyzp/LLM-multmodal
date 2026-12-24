import torch
import torch
from transformers import AutoModelForCausalLM
from tqdm import tqdm

from 第八章.deepseek_vl2.models import DeepseekVLV2Processor, DeepseekVLV2ForCausalLM
from 第八章.deepseek_vl2.utils.io import load_pil_images

# specify the path to the model
#model_path = "C:/Users/xiaohua/.cache/huggingface/hub/models--deepseek-ai--deepseek-vl2-tiny/snapshots/66c54660eae7e90c9ba259bfdf92d07d6e3ce8aa"
model_path = "deepseek-ai/deepseek-vl2-tiny"
vl_chat_processor: DeepseekVLV2Processor = DeepseekVLV2Processor.from_pretrained(model_path)
tokenizer = vl_chat_processor.tokenizer

from peft import AutoPeftModelForCausalLM
model = AutoPeftModelForCausalLM.from_pretrained("./lora_saver/lora_query_key_value")
model = model.to("cuda")
model.eval()
model.print_trainable_parameters()

# multiple images/interleaved image-text
conversation = [
    {"role": "<|User|>","content": "类型#裤*版型#宽松*风格#性感*图案#线条*裤型#阔腿裤",},
    {"role": "<|Assistant|>", "content": ""}
]


# load images and prepare for inputs
pil_images = load_pil_images(conversation)
prepare_inputs = vl_chat_processor(
    conversations=conversation,
    images=pil_images,
    force_batchify=True,
    system_prompt=""
).to(model.device)

# run image encoder to get the image embeddings
inputs_embeds = model.prepare_inputs_embeds(**prepare_inputs)

# run the model to get the response
outputs = model.generate(
        inputs_embeds=inputs_embeds,
        input_ids=prepare_inputs.input_ids,
        images=prepare_inputs.images,
        images_seq_mask=prepare_inputs.images_seq_mask,
        images_spatial_crop=prepare_inputs.images_spatial_crop,
        attention_mask=prepare_inputs.attention_mask,
        past_key_values=None,

        pad_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=512,

        do_sample=False,
        use_cache=True,
    )

answer = tokenizer.decode(outputs[0][:].cpu().tolist(), skip_special_tokens=False)
print(answer)
print("-------------------------------------------------------")









