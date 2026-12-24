import torch,einops

import encoder
import decoder
import config

from vector_quantize_pytorch import VectorQuantize

class Tokenizer(torch.nn.Module):
    """
    1D Image Tokenizer
    """
    def __init__(self, config = config.Config()):
        super(Tokenizer, self).__init__()
        self.config = config
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        self.grid_size = self.image_size // self.patch_size

        scale = config.d_model ** -0.5
        #这个position_embedding 是加在图形上，以及加在补丁上
        self.positional_embedding = torch.nn.Parameter(scale * torch.randn(self.grid_size ** 2, config.d_model))  # [ 7*7, 384 ]
        self.encoder = encoder.Encoder(config,self.positional_embedding)
        self.decoder = decoder.Decoder(config,self.positional_embedding)

        self.vq =  VectorQuantize(
            dim = config.d_model,    codebook_size = config.codebook_size,     # codebook size
            # the exponential moving average decay, lower means the dictionary will change faster
            decay = 0.8,
            # the weight on the commitment loss
            commitment_weight = 1.)

    #模型训练用
    def forward(self, x):
        quantized, indices, commit_loss = self.encode(x)
        imaged = self.decoder(quantized)
        return imaged,commit_loss

    def encode(self, x):
        embedding = self.encoder(x)
        # torch.Size([2, 49, 384])   torch.Size([2, 49])   torch.Size([1])
        quantized, indices, commit_loss = self.vq(embedding)
        return quantized, indices,commit_loss


    def decode_tokens(self, tokens):
        """
        Decode Tokens
        :param tokens torch.Tensor: ids of tokens to decode
        """
        z_q = self.vq.get_codes_from_indices(tokens)
        #z_q = self.vq.get_output_from_indices(tokens)
        return self.decoder(z_q)


if __name__ == '__main__':
    tokenizer = Tokenizer(config.Config())
    image = torch.randn(size=(2, 1, 28, 28))
    imaged,commit_loss = tokenizer(image)
    print(imaged.shape)
    print(commit_loss)
