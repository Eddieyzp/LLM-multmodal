from 第九章.MultiModal_MultiModal_V1 import tokenizer

tokenizer_emo = tokenizer.Tokenizer()

from model import ViLT
import torch

device = "cuda"
model = ViLT()
save_path = "./saver/ViLT_generator.pth"
model.load_state_dict(torch.load(save_path),strict=False)

model.to(device)
model.eval()

from get_data_emotion import MNIST
ds = MNIST(is_train=False)

for i in range(10):
    img, inp_tok,tgt_tok = ds[i]
    text = tokenizer_emo.decode(tgt_tok)
    print(text)

    pre_text = ""
    prompt_token = tokenizer_emo.encode(text)
    prompt_token = torch.tensor([prompt_token]).long().to(device)

    image = torch.unsqueeze(img,0).to(device)
    result_token = model.generate(image = image,prompt=prompt_token, n_tokens_to_gen=12, top_k=5, temperature=0.99, device=device)[0].cpu().numpy()
    result_text = tokenizer_emo.decode(result_token)
    print(result_text)
    print("----------------------")






