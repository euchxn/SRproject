"""
YODA (You Only Diffuse Areas) — selective residual masking for inference.

Core idea: pixels where HAT already did a good job (small residual) get their
diffusion residual zeroed out, preserving HAT's high-PSNR reconstruction.
Only regions that genuinely need diffusion refinement keep their residual.

Spec reference: §5.
"""

import torch
import torch.nn.functional as F


# ====================================================================== #
#  Confidence Map
# ====================================================================== #
def compute_confidence_map(r_predicted, t, T, strategy="magnitude"):
    """
    Compute per-pixel confidence that HAT's output is sufficient.

    Parameters
    ----------
    r_predicted : (B, 3, H, W)  predicted clean residual
    t           : int            current timestep
    T           : int            total timesteps

    Returns
    -------
    M : (B, 1, H, W)  in [0, 1]
        1 → HAT sufficient (zero out residual)
        0 → diffusion needed (keep residual)
    """
    if strategy == "magnitude":
        magnitude = torch.abs(r_predicted).mean(dim=1, keepdim=True)  # (B,1,H,W)

        # Adaptive threshold: loose early, strict late
        progress = 1.0 - (t / T)                          # 0 → 1
        tau = 0.1 * (1.0 - progress) + 0.02 * progress    # decreasing threshold

        # Soft sigmoid mask
        temperature = 10.0
        M = torch.sigmoid((tau - magnitude) * temperature)

        # Spatial smoothing to avoid patch-boundary artifacts
        M = F.avg_pool2d(M, kernel_size=5, stride=1, padding=2)
        return M

    elif strategy == "gradient":
        # Sobel-based: high-frequency areas → diffusion needed
        sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
            dtype=r_predicted.dtype, device=r_predicted.device,
        ).reshape(1, 1, 3, 3).expand(3, 1, 3, 3)
        sobel_y = sobel_x.transpose(-1, -2)

        gray = r_predicted.mean(dim=1, keepdim=True)
        gx = F.conv2d(gray, sobel_x[:1], padding=1)
        gy = F.conv2d(gray, sobel_y[:1], padding=1)
        grad_mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)

        progress = 1.0 - (t / T)
        tau = 0.05 * (1.0 - progress) + 0.01 * progress
        temperature = 10.0
        M = torch.sigmoid((tau - grad_mag) * temperature)
        M = F.avg_pool2d(M, kernel_size=5, stride=1, padding=2)
        return M

    else:
        raise ValueError(f"Unknown strategy: {strategy}")


# ====================================================================== #
#  DDPM Sampling with YODA
# ====================================================================== #
@torch.no_grad()
def yoda_sample(unet, diffusion, i_hat, shape, device):
    """
    Full DDPM reverse process with YODA confidence masking.

    Parameters
    ----------
    unet      : trained UNet
    diffusion : GaussianDiffusion instance (holds schedule buffers)
    i_hat     : (B, 3, H, W)  HAT output (already HR resolution)
    shape     : tuple (B, 3, H, W)
    device    : torch device

    Returns
    -------
    sr : (B, 3, H, W) final super-resolved image
    """
    T = diffusion.T
    r_t = torch.randn(shape, device=device)

    for t in reversed(range(T)):
        t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)

        # Step 1 — predict noise
        unet_input = torch.cat([r_t, i_hat], dim=1)
        eps_pred = unet(unet_input, t_batch)

        # Step 2 — predict x_0 (clean residual)
        sqrt_alpha = diffusion.sqrt_alphas_cumprod[t]
        sqrt_one_minus = diffusion.sqrt_one_minus_alphas_cumprod[t]
        r_0_pred = (r_t - sqrt_one_minus * eps_pred) / sqrt_alpha
        r_0_pred = torch.clamp(r_0_pred, -1.0, 1.0)

        # Step 3 — YODA masking
        M_t = compute_confidence_map(r_0_pred, t, T)
        r_0_pred = (1.0 - M_t) * r_0_pred

        # Step 4 — DDPM posterior
        if t > 0:
            beta_t = diffusion.betas[t]
            alpha_t = diffusion.alphas[t]
            alpha_bar_t = diffusion.alphas_cumprod[t]
            alpha_bar_prev = diffusion.alphas_cumprod_prev[t]

            coef1 = beta_t * torch.sqrt(alpha_bar_prev) / (1.0 - alpha_bar_t)
            coef2 = (1.0 - alpha_bar_prev) * torch.sqrt(alpha_t) / (1.0 - alpha_bar_t)
            mean = coef1 * r_0_pred + coef2 * r_t

            var = diffusion.posterior_variance[t]
            noise = torch.randn_like(r_t)
            r_t = mean + torch.sqrt(var) * noise
        else:
            r_t = r_0_pred

    sr = i_hat + r_t
    return torch.clamp(sr, 0.0, 1.0)


# ====================================================================== #
#  DDIM Sampling with YODA (fast inference)
# ====================================================================== #
@torch.no_grad()
def yoda_ddim_sample(unet, diffusion, i_hat, shape, device, ddim_steps=50, eta=0.0):
    """
    DDIM accelerated sampling (T=1000 → ddim_steps).

    eta = 0.0 → deterministic
    eta = 1.0 → equivalent to DDPM
    """
    T = diffusion.T

    # Build sub-sequence of timesteps
    step_size = T // ddim_steps
    timesteps = list(range(0, T, step_size))     # [0, 20, 40, ..., 980]
    timesteps = list(reversed(timesteps))         # [980, 960, ..., 0]

    r_t = torch.randn(shape, device=device)

    for i, t in enumerate(timesteps):
        t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)
        t_prev = timesteps[i + 1] if i + 1 < len(timesteps) else 0

        # UNet prediction
        unet_input = torch.cat([r_t, i_hat], dim=1)
        eps_pred = unet(unet_input, t_batch)

        # Predict x_0
        alpha_bar_t = diffusion.alphas_cumprod[t]
        alpha_bar_prev = (
            diffusion.alphas_cumprod[t_prev] if t_prev > 0
            else torch.tensor(1.0, device=device)
        )

        r_0_pred = (r_t - torch.sqrt(1.0 - alpha_bar_t) * eps_pred) / torch.sqrt(alpha_bar_t)
        r_0_pred = torch.clamp(r_0_pred, -1.0, 1.0)

        # YODA masking
        M_t = compute_confidence_map(r_0_pred, t, T)
        r_0_pred = (1.0 - M_t) * r_0_pred

        # DDIM step
        sigma = (
            eta
            * torch.sqrt((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t))
            * torch.sqrt(1.0 - alpha_bar_t / alpha_bar_prev)
        )
        dir_xt = torch.sqrt(1.0 - alpha_bar_prev - sigma ** 2) * eps_pred
        noise = torch.randn_like(r_t) if t_prev > 0 else torch.zeros_like(r_t)

        r_t = torch.sqrt(alpha_bar_prev) * r_0_pred + dir_xt + sigma * noise

    sr = i_hat + r_t
    return torch.clamp(sr, 0.0, 1.0)


# ====================================================================== #
#  Tiled Diffusion for large images
# ====================================================================== #
@torch.no_grad()
def tiled_yoda_diffusion(
    unet, diffusion, i_hat,
    tile_size=192, tile_overlap=32,
    ddim_steps=50, eta=0.0, device="cuda",
):
    """
    Run YODA DDIM sampling tile-by-tile with linear blending.
    Same sliding-window logic as HAT inference.
    """
    B, C, H, W = i_hat.shape
    stride = tile_size - tile_overlap
    output = torch.zeros_like(i_hat)
    weight = torch.zeros(B, 1, H, W, device=device)

    for y in range(0, H, stride):
        for x in range(0, W, stride):
            y_end = min(y + tile_size, H)
            x_end = min(x + tile_size, W)
            y_start = y_end - tile_size
            x_start = x_end - tile_size

            hat_tile = i_hat[:, :, y_start:y_end, x_start:x_end]

            sr_tile = yoda_ddim_sample(
                unet=unet,
                diffusion=diffusion,
                i_hat=hat_tile,
                shape=(B, 3, tile_size, tile_size),
                device=device,
                ddim_steps=ddim_steps,
                eta=eta,
            )

            output[:, :, y_start:y_end, x_start:x_end] += sr_tile
            weight[:, :, y_start:y_end, x_start:x_end] += 1.0

    return output / weight
