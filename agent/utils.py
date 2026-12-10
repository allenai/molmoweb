import base64
from abc import ABC, abstractmethod
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image


def encode_image(image_np: np.ndarray) -> str:
    """Screenshot -> base64 PNG."""
    img = Image.fromarray(image_np.astype("uint8")).convert("RGB")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def openai_base_url(url: str | None, default: str) -> str:
    """`url` (or `default`) with a trailing /v1, as the OpenAI client expects."""
    base = (url or default).rstrip("/")
    return base if base.endswith("/v1") else f"{base}/v1"


class AgentBase(ABC):
    # Browser viewport (width, height) the agent is calibrated for; None = the env's default.
    VIEWPORT: tuple[int, int] | None = None
    # Whether the agent reads the accessibility tree, so the env has to extract it.
    NEEDS_AXTREE: bool = False

    @classmethod
    def from_eval_args(
        cls,
        endpoint: str | None = None,
        model_checkpoint: str | None = None,
        max_past_steps: int = 3,
        temperature: float = 0.7,
        top_p: float = 0.8,
        llm_response_format: type | None = None,
    ) -> "AgentBase":
        """Build the agent from benchmarks.evaluate's CLI arguments.

        Each agent keeps only the arguments it uses; everything else stays at the defaults
        set in its own file. The default uses none of them.
        """
        return cls()

    @abstractmethod
    def reset(self):
        """
        Abstract method to reset agent's memory
        """
        pass

    @abstractmethod
    def predict_action(self, obs: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """
        Abstract method to predict the next action given the current observation.
        Returns (raw model output, step dict).
        """
        pass

    @abstractmethod
    def get_last_model_inputs(self) -> dict[str, Any] | None:
        """
        Abstract method to get the last model inputs
        """
        pass
