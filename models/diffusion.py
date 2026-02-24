import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianDiffusion(nn.Module):
    """
    DDPM Gaussian Diffusion with linear beta schedule.

    Holds all noise-schedule tensors as registered buffers so they
    automatically follow ``.cuda()`` / ``.to(device)`` calls.

    Parameters from spec §4:
        T           = 1000
        beta_start  = 1e-4
        beta_end    = 0.02
    """

    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02):
        super().__init__()
        self.T = T

        betas = torch.linspace(beta_start, beta_end, T)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod)
        )
        self.register_buffer(
            "posterior_variance",
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )

    # ------------------------------------------------------------------ #
    def q_sample(self, x_0, t, noise=None):
        """
        Forward diffusion: add noise to clean signal.

        x_0   : (B, 3, H, W)  clean residual
        t     : (B,)           integer timesteps
        noise : optional pre-sampled noise

        return: noisy residual  r_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        sqrt_alpha = self.sqrt_alphas_cumprod[t][:, None, None, None]
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]

        return sqrt_alpha * x_0 + sqrt_one_minus * noise

    # ------------------------------------------------------------------ #
    def p_losses(self, model, x_0, i_hat, t, noise=None):
        """
        Compute simple MSE loss  ||ε − ε_θ||².

        model : UNet
        x_0   : clean residual (B, 3, H, W)
        i_hat : HAT output     (B, 3, H, W)
        t     : timesteps      (B,)
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        r_t = self.q_sample(x_0, t, noise)
        model_input = torch.cat([r_t, i_hat], dim=1)  # (B, 6, H, W)
        noise_pred = model(model_input, t)             # (B, 3, H, W)

        return F.mse_loss(noise_pred, noise)

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def p_sample(self, model, r_t, t_int, i_hat):
        """
        Single reverse-process step (DDPM).

        r_t   : current noisy residual  (B, 3, H, W)
        t_int : integer timestep (scalar)
        i_hat : condition                (B, 3, H, W)

        return: r_{t-1}
        """
        B = r_t.shape[0]
        t_batch = torch.full((B,), t_int, device=r_t.device, dtype=torch.long)

        model_input = torch.cat([r_t, i_hat], dim=1)
        eps_pred = model(model_input, t_batch)

        # Predict x_0
        sqrt_alpha = self.sqrt_alphas_cumprod[t_int]
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t_int]
        r_0_pred = (r_t - sqrt_one_minus * eps_pred) / sqrt_alpha
        r_0_pred = torch.clamp(r_0_pred, -1.0, 1.0)

        if t_int > 0:
            beta_t = self.betas[t_int]
            alpha_t = self.alphas[t_int]
            alpha_bar_t = self.alphas_cumprod[t_int]
            alpha_bar_prev = self.alphas_cumprod_prev[t_int]

            coef1 = beta_t * torch.sqrt(alpha_bar_prev) / (1.0 - alpha_bar_t)
            coef2 = (1.0 - alpha_bar_prev) * torch.sqrt(alpha_t) / (1.0 - alpha_bar_t)
            mean = coef1 * r_0_pred + coef2 * r_t

            var = self.posterior_variance[t_int]
            noise = torch.randn_like(r_t)
            r_t = mean + torch.sqrt(var) * noise
        else:
            r_t = r_0_pred

        return r_t
