# -*- coding: utf-8 -*-
"""
Gemini VLM adapter for Video-Claw / AIGC-Claw.

Replace backend/models/vlm_gemini.py with this file if your workflow uses Gemini for VLM/eval.
"""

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


class GeminiVLM:
    def __init__(self, base_url: str = "", api_key: str = "") -> None:
        self.base_url = base_url or Config.GOOGLE_GEMINI_BASE_URL or "https://api.qingyuntop.top"
        self.api_key = api_key or Config.GEMINI_API_KEY
        self.client = Gemini31Client(
            api_key=self.api_key,
            base_url=self.base_url,
            model="gemini3.1flashpreview",
        )

    def chat(
        self,
        text: str,
        images: Optional[List[str]] = None,
        model: str = "gemini3.1flashpreview",
        stream: bool = False,
        **kwargs,
    ) -> str:
        del stream, kwargs
        return str(
            self.client.generate_text(
                prompt=text,
                model=model or "gemini3.1flashpreview",
                media_sources=images or [],
                temperature=0.7,
            )
        )

    def query(self, prompt: str, image_urls: Optional[List[str]] = None, model: str = "gemini3.1flashpreview") -> str:
        return self.chat(prompt, images=image_urls or [], model=model)


# Some versions import Gemini from vlm_gemini.py; keep an alias for compatibility.
Gemini = GeminiVLM
