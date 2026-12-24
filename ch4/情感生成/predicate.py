import torch
import model

import tokenizer
tokenizer_emo = tokenizer.Tokenizer(model_path="../vocab/my_model.model")

device = "cuda"
model = model.GeneratorModule(d_model=384,num_heads=6)
model.to(device)

save_path = "./saver/generator_model.pth"
model.load_state_dict(torch.load(save_path),strict=False)

model.to(device)
model.eval()

for _ in range(10):
    text = "位置"
    prompt_token = tokenizer_emo.encode(text)
    prompt_token = torch.tensor([prompt_token]).long().to(device)
    result_token = model.generate(prompt=prompt_token,n_tokens_to_gen=64,top_k=5,temperature=0.99,device=device)[0].cpu().numpy()
    text = tokenizer_emo.decode(result_token).split("※")[0]
    print(text)





