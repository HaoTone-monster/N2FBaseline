# -*- coding: utf-8 -*-
"""
Gemini 3.1 direct client for Video-Claw / AIGC-Claw.

This client follows the user's provided generateContent-style Gemini wrapper:
- POST {BASE_URL}/v1beta/models/{model}:generateContent?key={api_key}
- supports text generation, image understanding, and image generation/editing
- supports local file / URL / base64 media input

Environment/config expectations:
- Config.GEMINI_API_KEY
- Config.GOOGLE_GEMINI_BASE_URL, recommended value for the user's proxy:
  https://api.qingyuntop.top

If your provider uses official Google endpoint, set:
  https://generativelanguage.googleapis.com
or
  https://generativelanguage.googleapis.com/v1beta
"""

from __future__ import annotations

import base64
import mimetypes
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import requests

try:
    from config import Config
except Exception:  # allows standalone import tests
    Config = None  # type: ignore


@dataclass
class GeminiPartImage:
    data: bytes
    mime_type: str = "image/png"
    text: str = ""


class Gemini31Client:
    """Small direct Gemini generateContent client."""

    API_PATH = "/v1beta/models/{model}:generateContent"

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = "gemini3.1flashpreview",
        retry_times: int = 3,
        retry_delay: float = 1.0,
        timeout: int = 1200,
    ) -> None:
        cfg_key = getattr(Config, "GEMINI_API_KEY", "") if Config else ""
        cfg_url = getattr(Config, "GOOGLE_GEMINI_BASE_URL", "") if Config else ""
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or cfg_key
        self.base_url = self._normalize_base_url(
            base_url or os.environ.get("GEMINI_BASE_URL") or cfg_url or "https://api.qingyuntop.top"
        )
        self.model = model
        self.retry_times = retry_times
        self.retry_delay = retry_delay
        self.timeout = timeout
        self._local = threading.local()

        if not self.api_key:
            raise ValueError("Gemini API Key is empty. Please set GEMINI_API_KEY or config.yaml api_providers.gemini.api_key.")

    @staticmethod
    def _normalize_base_url(base_url: str) -> str:
        base_url = (base_url or "").rstrip("/")
        # User's wrapper expects BASE_URL without /v1beta.
        for suffix in ("/v1beta", "/v1", "/v1alpha"):
            if base_url.endswith(suffix):
                base_url = base_url[: -len(suffix)]
        return base_url

    def _session(self) -> requests.Session:
        if not hasattr(self._local, "session"):
            sess = requests.Session()
            sess.headers.update({"Content-Type": "application/json"})
            self._local.session = sess
        return self._local.session

    def _url(self, model: Optional[str] = None) -> str:
        model = model or self.model
        return f"{self.base_url}{self.API_PATH.format(model=model)}?key={self.api_key}"

    @staticmethod
    def guess_mime(path_or_url: str, default: str = "image/png") -> str:
        mt, _ = mimetypes.guess_type(path_or_url)
        return mt or default

    @staticmethod
    def _is_probably_base64(text: str) -> bool:
        if not isinstance(text, str) or len(text) < 64:
            return False
        if text.startswith("data:"):
            return True
        return re.fullmatch(r"[A-Za-z0-9+/=\n\r]+", text[:512]) is not None

    @classmethod
    def to_base64(cls, source: str, is_url: bool = False) -> Tuple[str, str]:
        """Return (base64_data, mime_type)."""
        if source.startswith("data:"):
            header, data = source.split(",", 1)
            m = re.search(r"data:([^;]+);base64", header)
            return data, (m.group(1) if m else "image/png")

        if is_url or source.startswith(("http://", "https://")):
            resp = requests.get(source, timeout=120)
            resp.raise_for_status()
            mime = resp.headers.get("Content-Type", "").split(";")[0] or cls.guess_mime(source)
            return base64.b64encode(resp.content).decode("utf-8"), mime

        if Path(source).is_file():
            p = Path(source)
            return base64.b64encode(p.read_bytes()).decode("utf-8"), cls.guess_mime(str(p))

        # Raw base64 string. The caller may override mime via media_mime_types.
        if cls._is_probably_base64(source):
            return source, "image/png"

        raise FileNotFoundError(f"Media source not found and not URL/base64: {source}")

    def _post(self, payload: Dict[str, Any], model: Optional[str] = None) -> Dict[str, Any]:
        last_error: Optional[Exception] = None
        for attempt in range(1, self.retry_times + 1):
            try:
                resp = self._session().post(self._url(model), json=payload, timeout=self.timeout)
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:
                last_error = exc
                if attempt < self.retry_times:
                    time.sleep(self.retry_delay * (2 ** (attempt - 1)))
        raise RuntimeError(f"Gemini request failed after {self.retry_times} attempts: {last_error}") from last_error

    @staticmethod
    def extract_text(response: Dict[str, Any]) -> str:
        try:
            parts = response.get("candidates", [])[0].get("content", {}).get("parts", [])
        except Exception:
            parts = []
        texts: List[str] = []
        for part in parts:
            if "text" in part and not part.get("thought", False):
                texts.append(part["text"])
        if texts:
            return "\n".join(texts).strip()
        raise ValueError(f"Gemini response does not contain text: {response}")

    @staticmethod
    def extract_images(response: Dict[str, Any]) -> List[GeminiPartImage]:
        images: List[GeminiPartImage] = []
        candidates = response.get("candidates") or []
        for cand in candidates:
            parts = cand.get("content", {}).get("parts", []) or []
            for part in parts:
                # Google sometimes uses inline_data, some proxies use inlineData.
                inline = part.get("inline_data") or part.get("inlineData")
                if inline and inline.get("data"):
                    mime = inline.get("mime_type") or inline.get("mimeType") or "image/png"
                    try:
                        images.append(GeminiPartImage(base64.b64decode(inline["data"]), mime))
                    except Exception:
                        continue
        return images

    def generate_text(
        self,
        prompt: str,
        model: str = "gemini3.1flashpreview",
        media_sources: Optional[Iterable[str]] = None,
        media_mime_types: Optional[Iterable[str]] = None,
        system_instruction: Optional[str] = None,
        temperature: float = 0.7,
        top_p: float = 0.95,
        include_thinking: bool = False,
        thinking_budget: int = 32768,
        raw: bool = False,
    ) -> str | Dict[str, Any]:
        parts: List[Dict[str, Any]] = []
        mime_list = list(media_mime_types or [])
        for idx, src in enumerate(media_sources or []):
            b64, detected_mime = self.to_base64(str(src))
            mime = mime_list[idx] if idx < len(mime_list) else detected_mime
            parts.append({"inline_data": {"mime_type": mime, "data": b64}})
        parts.append({"text": prompt})

        payload: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": temperature,
                "topP": top_p,
                "thinkingConfig": {
                    "includeThoughts": include_thinking,
                    "thinkingBudget": thinking_budget,
                },
            },
        }
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        rsp = self._post(payload, model=model)
        return rsp if raw else self.extract_text(rsp)

    def generate_image(
        self,
        prompt: str,
        model: str = "gemini3.1imagepreview",
        reference_images: Optional[Iterable[str]] = None,
        save_dir: str = "outputs",
        session_id: Optional[str] = None,
        temperature: float = 1.0,
        top_p: float = 0.95,
    ) -> List[str]:
        os.makedirs(save_dir, exist_ok=True)
        parts: List[Dict[str, Any]] = []
        for src in reference_images or []:
            b64, mime = self.to_base64(str(src))
            parts.append({"inline_data": {"mime_type": mime, "data": b64}})
        parts.append({"text": prompt})

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": temperature,
                "topP": top_p,
                # Required by Gemini image-generation style APIs/proxies.
                "responseModalities": ["TEXT", "IMAGE"],
            },
        }
        rsp = self._post(payload, model=model)
        images = self.extract_images(rsp)

        # Some proxy implementations may return text with an image URL instead of inline_data.
        if not images:
            text = ""
            try:
                text = self.extract_text(rsp)
            except Exception:
                pass
            urls = re.findall(r"https?://[^\s)\]\\\"']+", text or "")
            paths: List[str] = []
            for i, url in enumerate(urls):
                try:
                    ext = os.path.splitext(url.split("?", 1)[0])[1] or ".png"
                    name = f"gemini_{session_id or 'nosess'}_{int(time.time())}_{i}_{uuid.uuid4().hex[:6]}{ext}"
                    out = os.path.join(save_dir, name)
                    r = requests.get(url, timeout=300)
                    r.raise_for_status()
                    Path(out).write_bytes(r.content)
                    paths.append(out)
                except Exception:
                    continue
            if paths:
                return paths
            raise RuntimeError(f"Gemini image model returned no inline image. Raw response: {rsp}")

        output_paths: List[str] = []
        for i, img in enumerate(images):
            ext = ".png"
            if "jpeg" in img.mime_type or "jpg" in img.mime_type:
                ext = ".jpg"
            elif "webp" in img.mime_type:
                ext = ".webp"
            name = f"gemini_{session_id or 'nosess'}_{int(time.time())}_{i}_{uuid.uuid4().hex[:6]}{ext}"
            out = os.path.join(save_dir, name)
            Path(out).write_bytes(img.data)
            output_paths.append(os.path.abspath(out))
        return output_paths
