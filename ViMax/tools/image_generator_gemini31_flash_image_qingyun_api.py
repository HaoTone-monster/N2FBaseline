import os
import asyncio
from io import BytesIO
from typing import List, Optional

from PIL import Image

from gemini_client import GeminiClient
from interfaces.image_output import ImageOutput
from utils.rate_limiter import RateLimiter


class ImageGeneratorGemini31FlashImageQingyunAPI:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-3.1-flash-image-preview",
        rate_limiter: Optional[RateLimiter] = None,
        use_bearer_auth: bool = False,
    ):
        api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("未找到 GEMINI_API_KEY 或 GOOGLE_API_KEY，也没有在 yaml 里提供 api_key")

        self.model = model
        self.rate_limiter = rate_limiter
        self.client = GeminiClient(
            api_key=api_key,
            model=model,
            use_bearer_auth=use_bearer_auth,
        )

    async def generate_single_image(
        self,
        prompt: str,
        reference_image_paths: List[str] = [],
        size: Optional[str] = None,
        **kwargs,
    ) -> ImageOutput:
        if self.rate_limiter:
            await self.rate_limiter.acquire()

        final_prompt = (
            "Generate this shot as a high-quality 2D anime movie frame. "
            "No photorealism, no live-action look, no realistic facial texture. "
            "Use anime facial design, clean line art, cel shading, and consistent anime style.\n\n"
            + (prompt or "A cinematic movie still")
        )
        if size:
            final_prompt = f"{final_prompt}\n\nTarget image size / aspect ratio: {size}."

        # 修改风格
        system_instruction = (
            "You are generating a cinematic image for video production. "
            "The output must be in a consistent high-quality 2D anime movie style. "
            "No photorealism, no live-action look, no realistic skin texture. "
            "Use anime-style faces, anime eyes, cel shading, stylized line art, "
            "and preserve character identity from the references. "
            "Return an image only."
        )

        image_bytes = await asyncio.to_thread(
            self.client.generate_first_image_bytes,
            prompt=final_prompt,
            input_images=reference_image_paths,
            system_instruction=system_instruction,
            model=self.model,
            temperature=0.7,
            top_p=0.95,
        )

        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        return ImageOutput(fmt="pil", ext="png", data=image)