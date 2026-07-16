# -*- coding: utf-8 -*-
"""
Unified VLM client for AIGC-Claw / Video-Claw.

This version is aligned with config.yaml using Gemini as the VLM backend:

models:
  vlm: "gemini-3.1-pro-preview"
  eval: "gemini-3.1-pro-preview"

Why this file is needed:
- The original version imports and initializes QwenVLClient/GPTVLClient at startup.
- If local files like vlm_dashscope.py or vlm_gpt.py are missing, backend startup can fail.
- This version initializes Gemini by default and lazily imports Qwen/GPT only if you explicitly use those models.
- If an unknown/non-Gemini model is accidentally passed, it falls back to Gemini instead of crashing.
"""

from __future__ import annotations

import base64 as b64
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, List, Optional, Sequence


# -----------------------------------------------------------------------------
# Make backend import paths stable when running from backend/ or project root.
# -----------------------------------------------------------------------------
models_dir = os.path.dirname(os.path.abspath(__file__))
backend_dir = os.path.dirname(models_dir)
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)


try:
    from config import Config
except Exception:  # pragma: no cover - keep import safe during standalone tests
    Config = None  # type: ignore


logger = logging.getLogger(__name__)


DEFAULT_GEMINI_VLM_MODEL = "gemini-3.1-pro-preview"


class VLM:
    """
    Unified VLM wrapper.

    Main route:
        GeminiVLClient for gemini-* models.

    Lazy fallback routes:
        QwenVLClient for qwen/kimi/dashscope models, only imported when needed.
        GPTVLClient for gpt/openai models, only imported when needed.

    Public API kept compatible with the original file:
        VLM(...).query(prompt, image_paths=None, model="...", session_id=None)
    """

    def __init__(
        self,
        dashscope_api_key: Optional[str] = None,
        dashscope_base_url: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        gemini_base_url: Optional[str] = None,
        gpt_api_key: Optional[str] = None,
        gpt_base_url: Optional[str] = None,
        proxy: Optional[str] = None,
        fallback_to_gemini: bool = True,
    ):
        self.dashscope_api_key = dashscope_api_key
        self.dashscope_base_url = dashscope_base_url
        self.gemini_api_key = gemini_api_key
        self.gemini_base_url = gemini_base_url
        self.gpt_api_key = gpt_api_key
        self.gpt_base_url = gpt_base_url
        self.proxy = proxy
        self.fallback_to_gemini = fallback_to_gemini

        self._gemini_client = None
        self._dashscope_client = None
        self._gpt_client = None

        # Initialize Gemini immediately because your current config depends on it.
        self._gemini_client = self._build_gemini_client()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def query(
        self,
        prompt: str,
        image_paths: Optional[List[str]] = None,
        model: str = DEFAULT_GEMINI_VLM_MODEL,
        session_id: Optional[str] = None,
    ) -> str:
        """
        Query a vision-language model.

        Args:
            prompt: Text prompt.
            image_paths: Local image paths, file:// URLs, http(s) URLs, or data:image/... base64 URLs.
            model: Model id. Gemini is recommended for your current config.
            session_id: Optional session id for logging.

        Returns:
            Model response text.
        """
        if not model:
            model = DEFAULT_GEMINI_VLM_MODEL

        normalized_images = self._normalize_image_paths(image_paths)
        self._log_request(prompt, normalized_images, model, session_id)

        model_lower = model.lower()
        is_gemini = "gemini" in model_lower
        is_gpt = "gpt" in model_lower or "openai" in model_lower
        is_dashscope = any(x in model_lower for x in ("qwen", "kimi", "dashscope"))

        if is_gemini:
            return self._query_gemini(
                prompt=prompt,
                image_paths=normalized_images,
                model=model,
            )

        if is_gpt:
            try:
                return self._query_gpt(
                    prompt=prompt,
                    image_paths=normalized_images,
                    model=model,
                )
            except Exception as e:
                if self.fallback_to_gemini:
                    logger.warning(
                        "GPT VLM route failed or is unavailable. Fallback to Gemini. "
                        "model=%s error=%s",
                        model,
                        e,
                    )
                    return self._query_gemini(
                        prompt=prompt,
                        image_paths=normalized_images,
                        model=DEFAULT_GEMINI_VLM_MODEL,
                    )
                raise

        if is_dashscope:
            try:
                return self._query_dashscope(
                    prompt=prompt,
                    image_paths=normalized_images,
                    model=model,
                )
            except Exception as e:
                if self.fallback_to_gemini:
                    logger.warning(
                        "DashScope/Qwen VLM route failed or is unavailable. Fallback to Gemini. "
                        "model=%s error=%s",
                        model,
                        e,
                    )
                    return self._query_gemini(
                        prompt=prompt,
                        image_paths=normalized_images,
                        model=DEFAULT_GEMINI_VLM_MODEL,
                    )
                raise

        # Unknown model: use Gemini by default. This prevents frontend/model-cache
        # mismatches from crashing the workflow.
        logger.warning(
            "Unknown VLM model=%s. Fallback to Gemini model=%s.",
            model,
            DEFAULT_GEMINI_VLM_MODEL,
        )
        return self._query_gemini(
            prompt=prompt,
            image_paths=normalized_images,
            model=DEFAULT_GEMINI_VLM_MODEL,
        )

    # ------------------------------------------------------------------
    # Gemini route
    # ------------------------------------------------------------------

    def _build_gemini_client(self):
        try:
            try:
                from models.vlm_gemini import GeminiVLClient
            except ImportError:
                from vlm_gemini import GeminiVLClient  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "Failed to import GeminiVLClient. Please check backend/models/vlm_gemini.py"
            ) from e

        candidates = [
            {"api_key": self.gemini_api_key, "base_url": self.gemini_base_url},
            {"api_key": self.gemini_api_key},
            {},
        ]

        last_error = None
        for kwargs in candidates:
            clean_kwargs = {k: v for k, v in kwargs.items() if v is not None}
            try:
                return GeminiVLClient(**clean_kwargs)
            except TypeError as e:
                last_error = e
                continue

        raise RuntimeError(f"Failed to initialize GeminiVLClient: {last_error}")

    def _query_gemini(self, prompt: str, image_paths: List[str], model: str) -> str:
        client = self._gemini_client or self._build_gemini_client()
        self._gemini_client = client

        if not hasattr(client, "chat"):
            raise RuntimeError(
                "GeminiVLClient has no chat method. Please check backend/models/vlm_gemini.py"
            )

        # Different local versions may use slightly different signatures.
        call_candidates = [
            {"text": prompt, "images": image_paths, "model": model},
            {"prompt": prompt, "image_paths": image_paths, "model": model},
            {"prompt": prompt, "images": image_paths, "model": model},
            {"text": prompt, "images": image_paths},
            {"prompt": prompt, "image_paths": image_paths},
            {"prompt": prompt, "images": image_paths},
            {"text": prompt},
            {"prompt": prompt},
        ]

        last_error = None
        for kwargs in call_candidates:
            try:
                result = client.chat(**kwargs)
                return self._ensure_text(result)
            except TypeError as e:
                last_error = e
                continue

        raise RuntimeError(f"Failed to call GeminiVLClient.chat: {last_error}")

    # ------------------------------------------------------------------
    # DashScope/Qwen route, lazy imported.
    # ------------------------------------------------------------------

    def _build_dashscope_client(self):
        try:
            try:
                from models.vlm_dashscope import QwenVLClient
            except ImportError:
                from vlm_dashscope import QwenVLClient  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "DashScope/Qwen VLM client is unavailable. "
                "Missing backend/models/vlm_dashscope.py or import dependency."
            ) from e

        candidates = [
            {"api_key": self.dashscope_api_key, "base_url": self.dashscope_base_url},
            {"api_key": self.dashscope_api_key},
            {},
        ]

        last_error = None
        for kwargs in candidates:
            clean_kwargs = {k: v for k, v in kwargs.items() if v is not None}
            try:
                return QwenVLClient(**clean_kwargs)
            except TypeError as e:
                last_error = e
                continue

        raise RuntimeError(f"Failed to initialize QwenVLClient: {last_error}")

    def _query_dashscope(self, prompt: str, image_paths: List[str], model: str) -> str:
        client = self._dashscope_client or self._build_dashscope_client()
        self._dashscope_client = client

        file_urls = self._prepare_dashscope_images(image_paths)

        call_candidates = [
            {"text": prompt, "images": file_urls, "model": model, "stream": False},
            {"text": prompt, "images": file_urls, "model": model},
            {"prompt": prompt, "image_paths": file_urls, "model": model},
            {"text": prompt, "images": file_urls},
            {"prompt": prompt, "image_paths": file_urls},
            {"text": prompt},
            {"prompt": prompt},
        ]

        last_error = None
        for kwargs in call_candidates:
            try:
                result = client.chat(**kwargs)
                return self._ensure_text(result)
            except TypeError as e:
                last_error = e
                continue

        raise RuntimeError(f"Failed to call QwenVLClient.chat: {last_error}")

    # ------------------------------------------------------------------
    # GPT route, lazy imported.
    # ------------------------------------------------------------------

    def _build_gpt_client(self):
        try:
            try:
                from models.vlm_gpt import GPTVLClient
            except ImportError:
                from vlm_gpt import GPTVLClient  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "GPT VLM client is unavailable. Missing backend/models/vlm_gpt.py or dependency."
            ) from e

        proxy = self.proxy
        if proxy is None and Config is not None:
            try:
                proxy = Config.provider_proxy("openai")
            except Exception:
                proxy = None

        candidates = [
            {"api_key": self.gpt_api_key, "base_url": self.gpt_base_url, "proxy": proxy},
            {"api_key": self.gpt_api_key, "base_url": self.gpt_base_url},
            {"api_key": self.gpt_api_key},
            {},
        ]

        last_error = None
        for kwargs in candidates:
            clean_kwargs = {k: v for k, v in kwargs.items() if v is not None}
            try:
                return GPTVLClient(**clean_kwargs)
            except TypeError as e:
                last_error = e
                continue

        raise RuntimeError(f"Failed to initialize GPTVLClient: {last_error}")

    def _query_gpt(self, prompt: str, image_paths: List[str], model: str) -> str:
        client = self._gpt_client or self._build_gpt_client()
        self._gpt_client = client

        call_candidates = [
            {"text": prompt, "images": image_paths, "model": model},
            {"prompt": prompt, "image_paths": image_paths, "model": model},
            {"text": prompt, "images": image_paths},
            {"prompt": prompt, "image_paths": image_paths},
            {"text": prompt},
            {"prompt": prompt},
        ]

        last_error = None
        for kwargs in call_candidates:
            try:
                result = client.chat(**kwargs)
                return self._ensure_text(result)
            except TypeError as e:
                last_error = e
                continue

        raise RuntimeError(f"Failed to call GPTVLClient.chat: {last_error}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _normalize_image_paths(self, image_paths: Optional[Sequence[Any]]) -> List[str]:
        if not image_paths:
            return []

        result: List[str] = []
        for p in image_paths:
            if p is None:
                continue
            if isinstance(p, Path):
                result.append(str(p))
            elif isinstance(p, str):
                result.append(p)
            elif isinstance(p, dict):
                for key in ("path", "file_path", "local_path", "image_path", "url"):
                    if p.get(key):
                        result.append(str(p[key]))
                        break
            else:
                result.append(str(p))
        return result

    def _prepare_dashscope_images(self, image_paths: List[str]) -> List[str]:
        """
        DashScope VLM usually expects URL/file:// style images.
        Base64 data URLs are decoded into temporary files.
        """
        file_urls: List[str] = []

        for p in image_paths:
            if not p:
                continue

            if p.startswith("data:"):
                try:
                    header, b64_data = p.split(",", 1)
                    mime_type = header.split(";")[0].replace("data:", "")
                    image_data = b64.b64decode(b64_data)
                    suffix = f".{mime_type.split('/')[-1]}" if "/" in mime_type else ".png"
                    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                        tmp.write(image_data)
                        temp_path = tmp.name
                    file_urls.append(f"file://{os.path.abspath(temp_path)}")
                except Exception as e:
                    logger.exception("Failed to process base64 image for DashScope VLM")
                    raise ValueError(f"无法解析 base64 图片: {e}") from e
            elif p.startswith(("http://", "https://", "file://")):
                file_urls.append(p)
            else:
                file_urls.append(f"file://{os.path.abspath(p)}")

        return file_urls

    def _ensure_text(self, result: Any) -> str:
        if result is None:
            return ""
        if isinstance(result, str):
            return result
        if isinstance(result, dict):
            for key in ("text", "content", "result", "response", "answer", "message"):
                value = result.get(key)
                if isinstance(value, str):
                    return value
            return str(result)
        return str(result)

    def _log_request(
        self,
        prompt: str,
        image_paths: List[str],
        model: str,
        session_id: Optional[str],
    ) -> None:
        print_model_input = False
        if Config is not None:
            try:
                print_model_input = bool(getattr(Config, "PRINT_MODEL_INPUT", False))
            except Exception:
                print_model_input = False

        if not print_model_input:
            logger.info(
                "VLM request routed: model=%s images=%d session_id=%s",
                model,
                len(image_paths),
                session_id,
            )
            return

        lines = [
            "---- VLM REQUEST ----",
            f"Prompt: {prompt}",
            f"Model: {model}",
        ]

        if image_paths:
            lines.append(f"Images: {len(image_paths)}")
            for p in image_paths:
                lines.append(" - [Base64图片]" if p.startswith("data:") else f" - {p}")

        if session_id:
            lines.append(f"Session ID: {session_id}")

        lines.append("-" * 30)
        logger.info("\n%s", "\n".join(lines))
