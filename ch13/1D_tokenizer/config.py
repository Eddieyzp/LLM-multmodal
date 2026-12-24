class Config:
    in_channels = 1
    d_model = 384
    image_size = 28
    patch_size = 4
    num_heads = 6
    num_layers = 3

    token_size = 12         #  C
    num_latent_tokens = 64  #  T  L  dim

    codebook_size = 4096
    codebook_embedding_dim = 256
    commitment_cost = 0.25

