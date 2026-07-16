# -*- coding: utf-8 -*-
"""
Gemini LLM adapter for Video-Claw / AIGC-Claw.

Replace backend/models/llm_gemini.py with this file.
It uses the direct GeminiClient style supplied by the user rather than OpenAI-compatible chat.completions.
"""

from __future__ import annotations

import logging
import os
import sys
import time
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


class Gemini:
    """Gemini text/VLM adapter with the same public interface as the original class."""

    def __init__(self, base_url: str = "", api_key: str = "") -> None:
        self.base_url = base_url or Config.GOOGLE_GEMINI_BASE_URL or "https://api.qingyuntop.top"
        self.api_key = api_key or Config.GEMINI_API_KEY
        self.max_attempts = 3
        self.client = Gemini31Client(
            api_key=self.api_key,
            base_url=self.base_url,
            model="gemini3.1flashpreview",
            retry_times=self.max_attempts,
            retry_delay=1.0,
        )

    def query(self, prompt: str, image_urls: Optional[List[str]] = None, model: str = "gemini3.1flashpreview") -> str:
        if not model:
            model = "gemini3.1flashpreview"
        image_urls = image_urls or []
        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                return str(
                    self.client.generate_text(
                        prompt=prompt,
                        model=model,
                        media_sources=image_urls,
                        temperature=0.7,
                        top_p=0.95,
                    )
                )
            except Exception as exc:
                last_error = exc
                logger.warning("Gemini request failed (%s/%s): %s", attempt, self.max_attempts, exc)
                if attempt < self.max_attempts:
                    time.sleep(2 * attempt)
        raise RuntimeError(f"Gemini: 达到最大重试次数，仍未获得有效响应: {last_error}") from last_error


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    client = Gemini()
    print(client.query("用一句话介绍你自己。", model="gemini3.1flashpreview"))
