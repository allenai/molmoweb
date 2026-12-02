import base64
import io
import logging

from transformers import AutoProcessor, AutoTokenizer, PreTrainedTokenizerBase, ProcessorMixin

logger = logging.getLogger(__name__)

# Default image patch size for vision-language models
# Note: Qwen3-VL uses 16, Qwen2.5-VL uses 14
# Reference: https://github.com/QwenLM/Qwen3-VL/blob/main/qwen-vl-utils/README.md
DEFAULT_PATCH_SIZE = 14


def load_tokenizer(name_or_path: str, **kwargs):
    return AutoTokenizer.from_pretrained(name_or_path, **kwargs)


def build_processor_kwargs(multimodal_inputs: dict | None = None) -> dict:

    modality_forced = {"return_tensors": "pt"}

    result = dict(multimodal_inputs) if multimodal_inputs else {}

    # return_tensors=None for text (input_ids as lists), "pt" for modality-specific outputs
    result["text_kwargs"] = {**result.get("text_kwargs", {}), "return_tensors": None}
    for key in ("audio_kwargs", "images_kwargs", "videos_kwargs"):
        if key in result:
            result[key] = {**result[key], **modality_forced}
        else:
            result[key] = modality_forced.copy()

    return result


def load_processor(name_or_path: str, **kwargs):
    try:
        proc = AutoProcessor.from_pretrained(name_or_path, **kwargs)
    except (OSError, ValueError) as e:
        logger.warning(f"Failed to load processor from {name_or_path}: {e}")
        proc = None

    # If HF returned a tokenizer, discard it.
    if isinstance(proc, PreTrainedTokenizerBase) or not isinstance(proc, ProcessorMixin):
        proc = None

    return proc


# SLIME_LAZY_PIXELS=1: rollout samples carry the screenshot data-URLs under this key instead of
# ~11 MB of bf16 pixel_values per image; trainer ranks rebuild the tensors (encode_train_images).
# Keeping decoded tensors for every in-flight turn put ~1.4 TB on the head node within 15 min.
LAZY_IMAGES_KEY = "lazy_image_data"


def decode_data_urls(image_data: list[str]):
    from PIL import Image

    images = []
    for data_url in image_data:
        b64_str = data_url.split(",", 1)[1] if "," in data_url else data_url
        images.append(Image.open(io.BytesIO(base64.b64decode(b64_str))).convert("RGB"))
    return images


def encode_train_images(processor, image_data: list[str], pixel_dtype=None) -> dict:
    """pixel_values/image_grid_thw exactly as the rollout's processor(text, images) call made them.

    The processor is called with a text holding one image placeholder per image, so the image
    branch sees the same inputs and kwargs as during rollout.
    """
    import torch

    images = decode_data_urls(image_data)
    image_token = getattr(processor, "image_token", "<|image_pad|>")
    text = "".join(f"<|vision_start|>{image_token}<|vision_end|>" for _ in images)
    out = processor(text=[text], **build_processor_kwargs({"images": images}))
    tensors = {k: v for k, v in out.items() if k not in ["input_ids", "attention_mask"] and isinstance(v, torch.Tensor)}
    if pixel_dtype is not None:
        tensors = {k: (v.to(pixel_dtype) if v.is_floating_point() else v) for k, v in tensors.items()}
    return tensors


def process_vision_info(prompt, processor):
    # TODO: temporary solution, will write image utils for slime later
    from qwen_vl_utils import process_vision_info as qwen_process_vision_info

    if hasattr(processor.image_processor, "patch_size"):
        image_patch_size = processor.image_processor.patch_size
    else:
        logger.info(f"Using default patch size: {DEFAULT_PATCH_SIZE}")
        image_patch_size = DEFAULT_PATCH_SIZE
    images, videos = qwen_process_vision_info(prompt, image_patch_size=image_patch_size)
    multimodal_inputs = {"images": images, "videos": videos}
    return multimodal_inputs


def encode_image_for_rollout_engine(image) -> str:
    """Load an image from path, ensure RGB, encode as PNG base64 string."""
    buffer = io.BytesIO()
    if image.mode != "RGB":
        image = image.convert("RGB")
    image.save(buffer, format="PNG")
    image_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{image_base64}"
