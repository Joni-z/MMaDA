import math

import torch


def flatten_image_latents(image_latents: torch.Tensor) -> torch.Tensor:
    return image_latents.flatten(2).transpose(1, 2).contiguous()


def unflatten_image_latents(image_latents: torch.Tensor) -> torch.Tensor:
    batch_size, seq_len, channels = image_latents.shape
    side = int(math.sqrt(seq_len))
    if side * side != seq_len:
        raise ValueError(f"Expected a square latent grid, got seq_len={seq_len}.")
    return image_latents.transpose(1, 2).reshape(batch_size, channels, side, side).contiguous()


def sample_rectified_flow_training_state(
    target_latents: torch.Tensor,
    min_t: float = 1e-3,
    max_t: float = 1.0,
):
    if not 0.0 <= min_t < max_t <= 1.0:
        raise ValueError(f"Invalid rectified flow time range: min_t={min_t}, max_t={max_t}")

    batch_size = target_latents.shape[0]
    noise = torch.randn_like(target_latents)
    timesteps = torch.rand(batch_size, device=target_latents.device, dtype=target_latents.dtype)
    timesteps = timesteps * (max_t - min_t) + min_t
    view_shape = (batch_size,) + (1,) * (target_latents.ndim - 1)
    timesteps_view = timesteps.view(view_shape)

    noisy_latents = (1.0 - timesteps_view) * noise + timesteps_view * target_latents
    target_velocity = target_latents - noise
    return noisy_latents, target_velocity, timesteps


def sinusoidal_timestep_embedding(
    timesteps: torch.Tensor,
    dim: int,
    max_period: int = 10000,
) -> torch.Tensor:
    half = dim // 2
    if half == 0:
        return timesteps[:, None]

    exponent = -math.log(max_period) * torch.arange(
        half,
        device=timesteps.device,
        dtype=torch.float32,
    ) / half
    freqs = exponent.exp()
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding
