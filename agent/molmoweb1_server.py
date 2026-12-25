"""HTTP server for MolmoWeb 1 (agent/molmoweb1.py): HF transformers, one model per GPU.

    CKPT=allenai/MolmoWeb-8B python -m agent.molmoweb1_server       # or allenai/MolmoWeb-4B

POST /predict {"prompt", "image_base64", "temperature", "top_p"} -> the raw model text.

Ported from MolmoWeb v1.0 (agent/fastapi_model_server.py + model_backends.HFActionPredictor),
PREDICTOR_TYPE=hf. Needs torch, transformers, molmo_utils, fastapi and uvicorn.
Env: CKPT (default allenai/MolmoWeb-8B), PORT (8001), HOST.
"""

import base64
import os
import queue
from io import BytesIO

import numpy as np
from PIL import Image

CKPT = os.environ.get("CKPT", "allenai/MolmoWeb-8B")
MAX_NEW_TOKENS = 1024
# Eval workers share the pool; a request that waits longer gets "all predictors are busy",
# which ends its episode. v1.0 waited 30 s, too short for 5+ workers per GPU.
PREDICTOR_WAIT_S = 600


class HFActionPredictor:
    def __init__(self, checkpoint: str, device: str | None = None, max_new_tokens: int = 1024, temperature: float = 0.7, top_p: float | None = 0.8):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

        self.processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True, padding_side="left")
        self.model = AutoModelForImageTextToText.from_pretrained(
            checkpoint,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            attn_implementation="sdpa",
        ).to(self.device)
        self.model.eval()

    def predict(self, prompt: str, image_np: np.ndarray, **kwargs) -> str | None:
        import torch
        from molmo_utils import process_vision_info

        image = Image.fromarray(image_np.astype("uint8")).convert("RGB")
        messages = [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image", "image": image},
        ]}]
        pil_images, _, _ = process_vision_info(messages)
        text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # return_mm_token_type_ids=False: HF uses token_type_ids to enable bidirectional attention
        # for image tokens, but molmoweb is trained with pure causal attention.
        inputs = self.processor(images=pil_images, text=text_input, padding=True, return_tensors="pt",
                                return_mm_token_type_ids=False).to(self.device)
        sample = self.top_p is not None
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=sample,
                **({"temperature": self.temperature, "top_p": self.top_p} if sample else {}),
            )

        generated_tokens = outputs[:, inputs["input_ids"].size(1):]
        text = self.processor.batch_decode(generated_tokens, skip_special_tokens=True)[0].strip()
        return text or None


def _decode_image(b64: str) -> np.ndarray:
    if "," in b64:
        b64 = b64.split(",")[1]
    return np.array(Image.open(BytesIO(base64.b64decode(b64))).convert("RGB"))


def create_app():
    import torch
    from fastapi import FastAPI
    from pydantic import BaseModel

    n_gpus = max(1, torch.cuda.device_count())
    pool: queue.Queue = queue.Queue(maxsize=n_gpus)
    print(f"Using checkpoint: {CKPT}; one predictor on each of {n_gpus} GPU(s)")
    for i in range(n_gpus):
        pool.put(HFActionPredictor(checkpoint=CKPT, device=f"cuda:{i}" if torch.cuda.is_available() else "cpu",
                                   max_new_tokens=MAX_NEW_TOKENS))

    app = FastAPI()

    class PredictRequest(BaseModel):
        prompt: str
        image_base64: str
        past_actions: list | None = None
        temperature: float | None = None
        top_p: float | None = None

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.post("/predict")
    def predict(request: PredictRequest):
        image_np = _decode_image(request.image_base64)
        try:
            predictor = pool.get(timeout=PREDICTOR_WAIT_S)
        except queue.Empty:
            return "Predictor error: All predictors are busy"
        saved = (predictor.temperature, predictor.top_p)
        try:
            if request.temperature is not None:
                predictor.temperature = request.temperature
            if request.top_p is not None:
                predictor.top_p = request.top_p
            try:
                return predictor.predict(request.prompt, image_np)
            except Exception as e:
                return f"Predictor error: {str(e)}"
        finally:
            predictor.temperature, predictor.top_p = saved
            pool.put(predictor)

    return app


def main() -> None:
    import uvicorn

    uvicorn.run(create_app(), host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8001")),
                log_level="warning")


if __name__ == "__main__":
    main()
