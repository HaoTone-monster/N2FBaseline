# -*- coding: utf-8 -*-
"""Gemini 3.1 Image Preview adapter for Video-Claw / AIGC-Claw."""

from __future__ import annotations

import logging
import os
import sys
from typing import List, Optional

models_dir = os.path.dirname(os.path.abspath(__file__))
backend_dir = os.path.dirname(models_dir)
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

try:
    from models.gemini_31_client import Gemini31Client
except ImportError:
    from gemini_31_client import Gemini31Client

from config import Config

logger = logging.getLogger(__name__)


class GeminiImageClient:
    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None) -> None:
        self.client = Gemini31Client(
            api_key=api_key or Config.GEMINI_API_KEY,
            base_url=base_url or Config.GOOGLE_GEMINI_BASE_URL or "https://api.qingyuntop.top",
            model="gemini3.1imagepreview",
            retry_times=3,
            retry_delay=1.0,
        )

    def generate_image(
        self,
        prompt: str,
        model: str = "gemini3.1imagepreview",
        size: str = "1920*1080",
        n: int = 1,
        session_id: Optional[str] = None,
        save_dir: Optional[str] = None,
        image_paths: Optional[List[str]] = None,
    ) -> List[str]:
        """
        Return local image paths. The `size` and `n` arguments are accepted for
        ImageClient compatibility; Gemini image preview may ignore exact size/n.
        """
        del n
        save_dir = save_dir or os.path.join(backend_dir, "code", "result", "image_client", session_id or "default")
        prompt_with_size = (
            f"{prompt}\n\n"
            f"Output aspect/size target: {size}. Keep the image clean, cinematic, high quality, no watermark, no text artifacts."
        )
        logger.info("GeminiImageClient: model=%s, refs=%s, save_dir=%s", model, len(image_paths or []), save_dir)
        return self.client.generate_image(
            prompt=prompt_with_size,
            model=model or "gemini3.1imagepreview",
            reference_images=image_paths or [],
            save_dir=save_dir,
            session_id=session_id,
        )
