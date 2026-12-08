"""DINOv2 image embedding, shared by training and serving.

Training (scripts/extract_embeddings.py) and the production detector must turn
an image into numbers in exactly the same way, so this one function is the only
place that does it. Heavy libraries are imported inside load_dinov2, so importing
this module never requires torch."""
from collections.abc import Callable, Sequence

DEFAULT_MODEL_ID = "facebook/dinov2-small"  # ViT-S/14, 384-dimensional embeddings
INPUT_SIZE = 224


def load_dinov2(
    model_id: str = DEFAULT_MODEL_ID,
    device: str | None = None,
    revision: str | None = None,
) -> tuple[Callable[[Sequence], "object"], str]:
    """Return (embed, description). embed takes RGB PIL images and returns a
    float32 array of shape (n, embedding_dim): the CLS token of the last layer."""
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModel

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(model_id, revision=revision).to(device).eval()
    if device == "cuda":
        model = model.half()
    dtype = next(model.parameters()).dtype
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def embed(images: Sequence) -> "np.ndarray":
        arrays = [
            np.asarray(
                im.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BICUBIC),
                dtype=np.float32,
            )
            / 255.0
            for im in images
        ]
        x = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).to(device)
        x = ((x - mean) / std).to(dtype)
        with torch.inference_mode():
            out = model(pixel_values=x).last_hidden_state[:, 0]
        return out.float().cpu().numpy()

    return embed, f"{model_id} on {device} (torch {torch.__version__})"