import logging
import asyncio
from typing import List, Optional
from PIL import Image

from google import genai
from google.genai import types
from google.genai.errors import ClientError

from interfaces.image_output import ImageOutput
from utils.retry import after_func
from utils.rate_limiter import RateLimiter
from tenacity import retry, stop_after_attempt


class ImageGeneratorGemini31FlashImageGoogleAPI:
    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.1-flash-image-preview",
        rate_limiter: Optional[RateLimiter] = None,
    ):
        self.model = model
        self.rate_limiter = rate_limiter
        self.client = genai.Client(api_key=api_key)

    def _size_to_aspect_ratio(self, size: Optional[str]) -> str:
        if not size:
            return "16:9"
        try:
            w, h = size.lower().split("x")
            w = int(w)
            h = int(h)
            if abs(w / h - 16 / 9) < 0.05:
                return "16:9"
            if abs(w / h - 9 / 16) < 0.05:
                return "9:16"
            if abs(w / h - 1.0) < 0.05:
                return "1:1"
            if abs(w / h - 4 / 3) < 0.05:
                return "4:3"
            if abs(w / h - 3 / 4) < 0.05:
                return "3:4"
        except Exception:
            pass
        return "16:9"

    @retry(stop=stop_after_attempt(3), after=after_func)
    async def generate_single_image(
        self,
        prompt: str,
        reference_image_paths: List[str] = [],
        size: Optional[str] = None,
        aspect_ratio: Optional[str] = None,
        **kwargs,
    ) -> ImageOutput:
        logging.info(f"Calling {self.model} to generate image...")

        if self.rate_limiter:
            await self.rate_limiter.acquire()

        reference_images = [Image.open(path) for path in reference_image_paths if path]
        final_aspect_ratio = aspect_ratio or self._size_to_aspect_ratio(size)

        max_retries = 3
        retry_delay = 5

        for attempt in range(max_retries):
            try:
                response = await self.client.aio.models.generate_content(
                    model=self.model,
                    contents=reference_images + [prompt],
                    config=types.GenerateContentConfig(
                        response_modalities=["IMAGE"],
                        image_config=types.ImageConfig(
                            aspect_ratio=final_aspect_ratio,
                        ),
                    ),
                )
                break
            except ClientError as e:
                if e.status_code == 429 and attempt < max_retries - 1:
                    wait_time = retry_delay * (2 ** attempt)
                    logging.warning(
                        f"Rate limit hit (429), retrying in {wait_time}s... "
                        f"(attempt {attempt + 1}/{max_retries})"
                    )
                    await asyncio.sleep(wait_time)
                else:
                    raise

        image = None
        text = ""
        for part in response.candidates[0].content.parts:
            if getattr(part, "text", None) is not None:
                text += part.text
            elif getattr(part, "inline_data", None) is not None:
                image = part.as_image()

        if image is None:
            logging.error(f"No image generated. The response text is: {text}")
            raise ValueError("No image generated")

        return ImageOutput(fmt="pil", ext="png", data=image)