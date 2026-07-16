# -*- coding: utf-8 -*-
"""Unified LLM client for AIGC-Claw / Video-Claw.

This file is a lightweight compatibility layer used by the pipeline code:

    from models.llm_client import LLM

It routes Gemini models to models.llm_gemini.Gemini, and only lazily imports
other providers when they are actually selected. This avoids server-startup
failures when unused provider adapters are absent.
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

from config import Config

logger = logging.getLogger(__name__)


def _import_gemini_class():
    try:
        from models.llm_gemini import Gemini
    except ImportError:
        from llm_gemini import Gemini  # type: ignore
    return Gemini


class LLM:
    """Unified text generation client.

    The project calls this class from several pipelines. Your current config is:

        llm / vlm / eval: gemini-3.1-pro-preview

    so Gemini is the main supported route here. Other providers are kept as lazy
    fallbacks so the file remains compatible with the upstream project without
    forcing missing optional modules to exist at import time.
    """

    def __init__(
        self,
        gemini_base_url: str = "",
        gemini_api_key: str = "",
        gpt_base_url: str = "",
        gpt_api_key: str = "",
        deepseek_base_url: str = "",
        deepseek_api_key: str = "",
        dashscope_api_key: str = "",
    ):
        self.gemini_base_url = gemini_base_url or Config.GOOGLE_GEMINI_BASE_URL
        self.gemini_api_key = gemini_api_key or Config.GEMINI_API_KEY
        self.gpt_base_url = gpt_base_url or Config.OPENAI_BASE_URL
        self.gpt_api_key = gpt_api_key or Config.OPENAI_API_KEY
        self.deepseek_base_url = deepseek_base_url or Config.DEEPSEEK_BASE_URL
        self.deepseek_api_key = deepseek_api_key or Config.DEEPSEEK_API_KEY
        self.dashscope_api_key = dashscope_api_key or Config.DASHSCOPE_API_KEY

    @staticmethod
    def full_to_half(text):
        """Convert full-width characters to half-width characters."""
        if not isinstance(text, str):
            return text
        translation_table = {0x3000: 0x0020}
        for i in range(65281, 65375):
            translation_table[i] = i - 65248
        return text.translate(translation_table)

    def query(
        self,
        prompt: str,
        image_urls: Optional[List[str]] = None,
        model: str = "",
        safe_content: bool = True,
        task_id: Optional[str] = None,
        web_search: bool = False,
    ) -> str:
        """Query the configured LLM.

        Args:
            prompt: User prompt.
            image_urls: Optional image paths/URLs. Gemini route passes these to
                llm_gemini.Gemini if that adapter supports them.
            model: Model id. Defaults to Config.LLM_MODEL.
            safe_content: Keep upstream behavior: normalize full-width chars.
            task_id: Optional task id for logs.
            web_search: Passed to providers that support it. Gemini route ignores
                it unless your llm_gemini adapter implements it.
        """
        image_urls = image_urls or []
        model = model or Config.LLM_MODEL or "gemini-3.1-pro-preview"

        if safe_content:
            prompt = self.full_to_half(prompt)

        if Config.PRINT_MODEL_INPUT:
            lines = [
                "---- LLM QUERY REQUEST ----",
                f"Model: {model}",
            ]
            if task_id:
                lines.append(f"Task ID: {task_id}")
            if image_urls:
                lines.append(f"Images: {len(image_urls)}")
                lines.extend(f" - {u}" for u in image_urls)
            lines.extend([
                f"Web Search: {web_search}",
                f"Prompt: {prompt[:200]}{'...' if len(prompt) > 200 else ''}",
                "-" * 30,
            ])
            logger.info("\n%s", "\n".join(lines))

        model_lower = model.lower()

        # Gemini route: your current config uses gemini-3.1-pro-preview.
        if "gemini" in model_lower:
            Gemini = _import_gemini_class()
            client = Gemini(base_url=self.gemini_base_url, api_key=self.gemini_api_key)
            result = client.query(prompt, image_urls=image_urls, model=model)

        elif "gpt" in model_lower or "sora" in model_lower:
            try:
                from models.llm_gpt import GPT
            except ImportError:
                from llm_gpt import GPT  # type: ignore
            client = GPT(
                base_url=self.gpt_base_url,
                api_key=self.gpt_api_key,
                proxy=Config.provider_proxy("openai"),
            )
            result = client.query(
                prompt,
                image_urls=image_urls,
                model=model,
                web_search=web_search,
            )

        elif model_lower.startswith("deepseek") and "v3.2" not in model_lower:
            try:
                from models.llm_deepseek import DeepSeek
            except ImportError:
                from llm_deepseek import DeepSeek  # type: ignore
            client = DeepSeek(
                base_url=self.deepseek_base_url,
                api_key=self.deepseek_api_key,
            )
            result = client.query(
                prompt,
                image_urls=image_urls,
                model=model,
                web_search=web_search,
            )

        else:
            # Qwen/Kimi/DeepSeek-v3.2 via DashScope. Only import when used.
            try:
                from models.llm_dashscope import QwenLLM
            except ImportError:
                from llm_dashscope import QwenLLM  # type: ignore
            client = QwenLLM(api_key=self.dashscope_api_key)
            result = client.query(
                prompt,
                image_urls=image_urls,
                model=model,
                web_search=web_search,
            )

        if safe_content:
            result = self.full_to_half(result)

        # Keep upstream behavior: remove empty lines.
        return "\n".join(line for line in str(result).split("\n") if line.strip())
