import base64
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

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
    temperature: float = 0.7
    top_p: float = 0.95
    include_thinking: bool = False
    thinking_budget: int = 32768
    raw: bool = False


class GeminiClient:
    """
    Lightweight Gemini text/multimodal client using a custom gateway.
    Compatible with your existing generateContent style endpoint.
    """

    API_PATH = "/v1beta/models/{model}:generateContent"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-2.5-pro",
        base_url: str = "https://api.qingyuntop.top",
        timeout: int = 1200,
        retry_times: int = 3,
        retry_delay: float = 1.0,
    ):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
        if not self.api_key:
            raise ValueError("Gemini API key is empty. Please set GEMINI_API_KEY or pass api_key.")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retry_times = retry_times
        self.retry_delay = retry_delay
        self._local = threading.local()
        self._base_headers = {"Content-Type": "application/json"}

    def _get_session(self) -> requests.Session:
        if not hasattr(self._local, "session"):
            session = requests.Session()
            session.headers.update(self._base_headers)
            self._local.session = session
        return self._local.session

    def _get_url(self) -> str:
        return f"{self.base_url}{self.API_PATH.format(model=self.model)}?key={self.api_key}"

    @staticmethod
    def _to_base64(source: str, is_url: bool) -> str:
        if is_url:
            resp = requests.get(source, timeout=120)
            resp.raise_for_status()
            return base64.b64encode(resp.content).decode("utf-8")
        source_path = Path(source)
        if source_path.is_file():
            return base64.b64encode(source_path.read_bytes()).decode("utf-8")
        return source

    def _post(self, payload: dict) -> dict:
        session = self._get_session()
        response = session.post(self._get_url(), json=payload, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    @staticmethod
    def _extract_text(response: dict) -> str:
        try:
            parts = response["candidates"][0]["content"]["parts"]
            texts = []
            for p in parts:
                if "text" in p and not p.get("thought", False):
                    texts.append(p["text"])
            if not texts:
                raise ValueError("No text parts found in Gemini response.")
            return "\n".join(texts).strip()
        except Exception as e:
            raise ValueError(f"Failed to parse Gemini text response: {e}\nRaw response: {response}")

    def generate(
        self,
        prompt: str,
        media_source: Optional[str] = None,
        mime_type: Optional[str] = None,
        is_url: bool = False,
        system_instruction: Optional[str] = None,
        history: Optional[list] = None,
        temperature: float = 0.7,
        top_p: float = 0.95,
        include_thinking: bool = False,
        thinking_budget: int = 32768,
        raw: bool = False,
        **_,
    ) -> Any:
        parts = []
        if media_source is not None:
            if not mime_type:
                raise ValueError("mime_type is required when media_source is provided.")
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
                contents.append({
                    "role": item["role"],
                    "parts": [{"text": item["text"]}],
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

        last_err = None
        for attempt in range(1, self.retry_times + 1):
            try:
                response = self._post(payload)
                return response if raw else self._extract_text(response)
            except Exception as e:
                last_err = e
                if attempt < self.retry_times:
                    time.sleep(self.retry_delay * (2 ** (attempt - 1)))
        raise last_err

    @staticmethod
    def extract_json_block(text: str) -> Any:
        """
        Extract the first JSON object/array from model output.
        """
        cleaned = re.sub(r"```json\s*|\s*```", "", text.strip(), flags=re.IGNORECASE).strip()
        for start_char, end_char in [("[", "]"), ("{", "}")]:
            start = cleaned.find(start_char)
            end = cleaned.rfind(end_char)
            if start != -1 and end != -1 and end > start:
                candidate = cleaned[start:end + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    continue
        raise ValueError(f"Could not parse JSON from Gemini output:\n{text}")

    def generate_json(self, *args, **kwargs) -> Any:
        text = self.generate(*args, **kwargs)
        return self.extract_json_block(text)