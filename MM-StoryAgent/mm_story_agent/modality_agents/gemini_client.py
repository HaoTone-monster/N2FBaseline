import base64
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import requests


@dataclass
class TextGenerationTask:
    prompt: str
    task_id: Optional[str] = None
    media_source: Optional[str] = None
    mime_type: Optional[str] = None
    is_url: bool = False
    system_instruction: Optional[str] = None
    history: Optional[list] = None
    temperature: float = 1.0
    top_p: float = 0.95
    include_thinking: bool = False
    thinking_budget: int = 32768
    raw: bool = False


@dataclass
class BatchResult:
    task_id: str
    result: Optional[Union[str, dict]] = None
    error: Optional[Exception] = None
    elapsed: float = 0.0

    @property
    def success(self) -> bool:
        return self.error is None


class GeminiClient:
    """
    兼容你当前项目风格的 Gemini REST 客户端。

    说明：
    1. generate()      -> 文本 / 多模态理解，返回文本
    2. generate_image() -> Gemini 原生图片生成/编辑，返回图片字节列表
    3. save_first_image() -> 直接保存第一张生成图片到本地

    注意：图片生成要使用图片模型，比如：
    - gemini-2.5-flash-image
    - gemini-3.1-flash-image-preview
    - gemini-3-pro-image-preview
    """

    BASE_URL = "https://api.qingyuntop.top"
    API_PATH = "/v1beta/models/{model}:generateContent"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.1-pro-preview",
        max_workers: int = 5,
        retry_times: int = 3,
        retry_delay: float = 1.0,
    ):
        self.api_key = api_key
        self.model = model
        self.max_workers = max_workers
        self.retry_times = retry_times
        self.retry_delay = retry_delay
        self._local = threading.local()

        self._base_headers = {
            "Content-Type": "application/json",
        }

    def _get_session(self) -> requests.Session:
        if not hasattr(self._local, "session"):
            session = requests.Session()
            session.headers.update(self._base_headers)
            self._local.session = session
        return self._local.session

    def _get_url(self, model: Optional[str] = None) -> str:
        use_model = model or self.model
        path = self.API_PATH.format(model=use_model)
        return "%s%s?key=%s" % (self.BASE_URL, path, self.api_key)

    import requests
    import time

    def _post(self, payload, model=None, max_retries=3):
        url = self._get_url(model=model)
        last_err = None

        for attempt in range(max_retries):
            try:
                print(f"[POST] attempt={attempt+1}, url={url}")

                response = requests.post(
                    url,
                    json=payload,
                    timeout=(30, 1200),   # connect timeout, read timeout
                    headers={
                        "Connection": "close",
                        "Content-Type": "application/json",
                    },
                )

                response.raise_for_status()
                return response.json()

            except requests.exceptions.ReadTimeout as e:
                last_err = e
                print(f"[WARN] ReadTimeout on attempt {attempt+1}/{max_retries}")
                time.sleep(5 * (attempt + 1))

            except requests.exceptions.RequestException as e:
                last_err = e
                print(f"[WARN] Request failed on attempt {attempt+1}/{max_retries}: {e}")
                time.sleep(5 * (attempt + 1))
        raise last_err

    @staticmethod
    def _to_base64(source: str, is_url: bool) -> str:
        if is_url:
            resp = requests.get(source, timeout=120)
            resp.raise_for_status()
            return base64.b64encode(resp.content).decode("utf-8")
        if Path(source).is_file():
            with open(source, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")
        return source

    @staticmethod
    def _guess_mime_type(path: str) -> str:
        suffix = Path(path).suffix.lower()
        mapping = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".mp4": "video/mp4",
        }
        return mapping.get(suffix, "application/octet-stream")

    @staticmethod
    def _extract_text(response: dict) -> str:
        try:
            parts = response["candidates"][0]["content"]["parts"]
            texts = []
            for p in parts:
                if "text" in p and not p.get("thought", False):
                    texts.append(p["text"])
            return "\n".join(texts)
        except (KeyError, IndexError) as e:
            raise ValueError("解析响应失败: %s\n原始响应: %s" % (e, response))

    @staticmethod
    def _extract_inline_images(response: dict) -> List[Dict[str, str]]:
        try:
            parts = response["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError) as e:
            raise ValueError("解析响应失败: %s\n原始响应: %s" % (e, response))

        images = []
        for p in parts:
            inline_data = p.get("inline_data") or p.get("inlineData")
            if inline_data and str(inline_data.get("mime_type", inline_data.get("mimeType", ""))).startswith("image/"):
                images.append({
                    "mime_type": inline_data.get("mime_type", inline_data.get("mimeType", "image/png")),
                    "data": inline_data["data"],
                })
        return images

    def generate(
        self,
        prompt: str,
        media_source: Optional[str] = None,
        mime_type: Optional[str] = None,
        is_url: bool = False,
        system_instruction: Optional[str] = None,
        history: Optional[list] = None,
        temperature: float = 1.0,
        top_p: float = 0.95,
        include_thinking: bool = False,
        thinking_budget: int = 32768,
        raw: bool = False,
        task_id=None,
        **_,
    ) -> Union[str, dict]:
        parts = []
        if media_source is not None:
            if not mime_type:
                raise ValueError("传入 media_source 时，mime_type 不能为空")
            parts.append({
                "inline_data": {
                    "mime_type": mime_type,
                    "data": self._to_base64(media_source, is_url),
                }
            })
        parts.append({"text": prompt})

        contents = []
        if history:
            for item in history:
                role = item.get("role", "user")
                if role == "assistant":
                    role = "model"
                elif role == "system":
                    role = "user"
                contents.append({
                    "role": role,
                    "parts": [{"text": item.get("text") or item.get("content", "")}],
                })
        contents.append({"role": "user", "parts": parts})

        payload = {
            "contents": contents,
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

        response = self._post(payload)
        return response if raw else self._extract_text(response)

    def generate_image(
        self,
        prompt: str,
        model: Optional[str] = None,
        input_images: Optional[List[str]] = None,
        system_instruction: Optional[str] = None,
        temperature: float = 0.8,
        top_p: float = 0.95,
        raw: bool = False,
    ) -> Union[List[Dict[str, str]], dict]:
        """
        使用 Gemini 原生图片模型生成/编辑图片。
        input_images 可以传多张本地路径作为参考图。
        """
        parts = []
        if input_images:
            for img_path in input_images:
                if not img_path or not os.path.exists(img_path):
                    continue
                parts.append({
                    "inline_data": {
                        "mime_type": self._guess_mime_type(img_path),
                        "data": self._to_base64(img_path, False),
                    }
                })
        parts.append({"text": prompt})

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": temperature,
                "topP": top_p,
            },
        }
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        response = self._post(payload, model=model)
        if raw:
            return response
        images = self._extract_inline_images(response)
        if not images:
            raise RuntimeError("模型返回中没有图片数据。原始响应: %s" % json.dumps(response, ensure_ascii=False)[:3000])
        return images

    def save_first_image(
        self,
        prompt: str,
        save_path: str,
        model: Optional[str] = None,
        input_images: Optional[List[str]] = None,
        system_instruction: Optional[str] = None,
        temperature: float = 0.8,
        top_p: float = 0.95,
    ) -> str:
        images = self.generate_image(
            prompt=prompt,
            model=model,
            input_images=input_images,
            system_instruction=system_instruction,
            temperature=temperature,
            top_p=top_p,
            raw=False,
        )
        img = images[0]
        image_bytes = base64.b64decode(img["data"])
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        with open(save_path, "wb") as f:
            f.write(image_bytes)
        return save_path
