import torch
import utils
import torch
import ddim
import cv2
import unet
timesteps = 200

"--------------------计算参数---------------------------"
# define beta schedule
betas = utils.linear_beta_schedule(timesteps=timesteps)
# define alphas
alphas = 1. - betas
alphas_cumprod = torch.cumprod(alphas, axis=0)
alphas_cumprod_prev = torch.nn.functional.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
# calculations for diffusion q(x_t | x_{t-1}) and others
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)
# calculations for posterior q(x_{t-1} | x_t, x_0)
posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)


"----------------------DDPM train moudle--------------------------------"
# forward diffusion (using the nice property)
def q_sample(x_start, t, noise=None):
    if noise is None:
        noise = torch.randn_like(x_start)
    sqrt_alphas_cumprod_t = utils.extract(sqrt_alphas_cumprod, t, x_start.shape)
    sqrt_one_minus_alphas_cumprod_t = utils.extract(
        sqrt_one_minus_alphas_cumprod, t, x_start.shape
    )
    return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise


def p_losses(denoise_model, x_start, t, noise=None, loss_type="l1"):
    # 先采样噪声
    if noise is None:
        noise = torch.randn_like(x_start)

    # 用采样得到的噪声去加噪图片
    x_noisy = q_sample(x_start=x_start, t=t, noise=noise)
    predicted_noise = denoise_model(x_noisy, t)

    # 根据加噪了的图片去预测采样的噪声
    if loss_type == 'l1':
        loss = torch.nn.functional.l1_loss(noise, predicted_noise)
    elif loss_type == 'l2':
        loss = torch.nn.functional.mse_loss(noise, predicted_noise)
    elif loss_type == "huber":
        loss = torch.nn.functional.smooth_l1_loss(noise, predicted_noise)
    else:
        raise NotImplementedError()

    return loss


"----------------------DDIM pred moudle--------------------------------"
import torch
import utils
from tqdm import tqdm

ddim_timesteps = timesteps//2
import numpy as np

import torch
import utils
from tqdm import tqdm


@torch.no_grad()
def p_sample(model, x, t, t_index):
    betas_t = utils.extract(betas, t, x.shape)
    sqrt_one_minus_alphas_cumprod_t = utils.extract(
        sqrt_one_minus_alphas_cumprod, t, x.shape
    )
    sqrt_recip_alphas_t = utils.extract(sqrt_recip_alphas, t, x.shape)

    # Equation 11 in the paper
    # Use our model (noise predictor) to predict the mean
    model_mean = sqrt_recip_alphas_t * (
            x - betas_t * model(x, t) / sqrt_one_minus_alphas_cumprod_t
    )

    if t_index == 0:
        return model_mean
    else:
        #使用DDIM
        posterior_variance_t = utils.extract(posterior_variance, t, x.shape)
        noise = torch.randn_like(x)
        # Algorithm 2 line 4:
        return model_mean + torch.sqrt(posterior_variance_t) * noise


@torch.no_grad()
def p_sample_loop(model, shape,clip_denoised = True,ddim_eta=0.0):
    c = timesteps // ddim_timesteps
    ddim_timestep_seq = np.asarray(list(range(0, timesteps, c)))
    ddim_timestep_seq = ddim_timestep_seq + 1
    # previous sequence
    ddim_timestep_prev_seq = np.append(np.array([0]), ddim_timestep_seq[:-1])

    device = next(model.parameters()).device



    batch_size = shape[0]
    # start from pure noise (for each example in the batch)
    sample_img  = torch.randn(shape, device=device)

    for i in tqdm(reversed(range(0, ddim_timesteps)), desc='sampling loop time step', total=ddim_timesteps):
        t = torch.full((batch_size,), ddim_timestep_seq[i], device=device, dtype=torch.long)
        prev_t = torch.full((batch_size,), ddim_timestep_prev_seq[i], device=device, dtype=torch.long)

        alpha_cumprod_t = utils.extract(alphas_cumprod, t, sample_img.shape)
        alpha_cumprod_t_prev = utils.extract(alphas_cumprod, prev_t, sample_img.shape)

        pred_noise = model(sample_img, t)

        pred_x0 = (sample_img - torch.sqrt((1. - alpha_cumprod_t)) * pred_noise) / torch.sqrt(alpha_cumprod_t)
        if clip_denoised:
            pred_x0 = torch.clamp(pred_x0, min=-1., max=1.)

        sigmas_t = ddim_eta * torch.sqrt(
            (1 - alpha_cumprod_t_prev) / (1 - alpha_cumprod_t) * (1 - alpha_cumprod_t / alpha_cumprod_t_prev))

        # 5. compute "direction pointing to x_t" of formula (12)
        pred_dir_xt = torch.sqrt(1 - alpha_cumprod_t_prev - sigmas_t ** 2) * pred_noise

        # 6. compute x_{t-1} of formula (12)
        x_prev = torch.sqrt(alpha_cumprod_t_prev) * pred_x0 + pred_dir_xt + sigmas_t * torch.randn_like(sample_img)

        sample_img = x_prev

    return sample_img.cpu().numpy()


@torch.no_grad()
def sample(model, image_size, batch_size=16, channels=3):
    return p_sample_loop(model, shape=(batch_size, channels, image_size, image_size))

if __name__ == '__main__':


    # 导入的依旧是一个unet模型
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = unet.Unet(dim=28, dim_mults=[1, 2, 4]).to(device)

    res = sample(model,image_size=28,batch_size=25,channels=1)
    print(res.shape)
