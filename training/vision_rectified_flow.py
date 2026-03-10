import torch

from models.rectified_flow import flatten_image_latents, sample_rectified_flow_training_state


def use_rectified_flow(config) -> bool:
    return config.model.mmada.get("vision_diffusion_type", "discrete") == "rectified_flow"


@torch.no_grad()
def prepare_t2i_batch_rectified_flow(
    *,
    vq_model,
    uni_prompting,
    pixel_values: torch.Tensor,
    texts,
    mask_id: int,
    min_t: float = 1e-3,
    max_t: float = 1.0,
):
    image_latents, image_token_ids = vq_model.encode(pixel_values)
    image_latents = flatten_image_latents(image_latents)
    noisy_latents, target_velocity, timesteps = sample_rectified_flow_training_state(
        image_latents,
        min_t=min_t,
        max_t=max_t,
    )

    image_placeholders = torch.full(
        (pixel_values.shape[0], image_token_ids.shape[-1]),
        mask_id,
        device=pixel_values.device,
        dtype=torch.long,
    )
    image_labels = torch.full_like(image_placeholders, uni_prompting.ignore_id)
    input_ids, attention_masks, labels = uni_prompting((texts, image_placeholders, image_labels), "t2i")

    image_token_ids = image_token_ids + len(uni_prompting.text_tokenizer)
    vision_t2i = {
        "image_latents": noisy_latents,
        "target_velocity": target_velocity,
        "timesteps": timesteps,
    }
    return input_ids, labels, attention_masks, image_token_ids, vision_t2i
