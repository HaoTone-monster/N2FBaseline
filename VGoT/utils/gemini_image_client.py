import base64
import os
from pathlib import Path
from typing import Optional

import requests


class GeminiImageClient:
    """
    Gemini image generation client for a custom generateContent gateway.
    It assumes the response contains image bytes inside content.parts[].inline_data.
    """

    API_PATH = "/v1beta/models/{model}:generateContent"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-3.1-flash-image-preview",
        base_url: str = "https://api.qingyuntop.top",
        timeout: int = 1200,
    ):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
        if not self.api_key:
            raise ValueError("Gemini API key is empty. Please set GEMINI_API_KEY or pass api_key.")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"Content-Type": "application/json"})

    def _get_url(self) -> str:
        return f"{self.base_url}{self.API_PATH.format(model=self.model)}?key={self.api_key}"

    @staticmethod
    def _file_to_base64(path: str) -> str:
        return base64.b64encode(Path(path).read_bytes()).decode("utf-8")

    def _extract_image_bytes(self, response_json: dict) -> bytes:
        try:
            parts = response_json["candidates"][0]["content"]["parts"]
        except Exception as e:
            raise ValueError(f"Invalid Gemini image response: {e}\nRaw: {response_json}")

        # Common gateway / Gemini shapes
        for p in parts:
            inline_data = p.get("inline_data") or p.get("inlineData")
            if inline_data and "data" in inline_data:
                mime_type = inline_data.get("mime_type") or inline_data.get("mimeType", "")
                if str(mime_type).startswith("image/"):
                    return base64.b64decode(inline_data["data"])

        raise ValueError(f"No image bytes found in Gemini image response.\nRaw: {response_json}")

    def generate_image(
        self,
        prompt: str,
        output_path: str,
        reference_image: Optional[str] = None,
        reference_mime_type: str = "image/png",
        system_instruction: Optional[str] = None,
        temperature: float = 0.8,
        top_p: float = 0.95,
        raw: bool = False,
    ):
        parts = []
        if reference_image:
            parts.append({
                "inline_data": {
                    "mime_type": reference_mime_type,
                    "data": self._file_to_base64(reference_image),
                }
            })
        parts.append({"text": prompt})

        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": parts
                }
            ],
            "generationConfig": {
                "responseModalities": ["Image"],
                "temperature": temperature,
                "topP": top_p,
            }
        }
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        resp = self.session.post(self._get_url(), json=payload, timeout=self.timeout)
        resp.raise_for_status()
        response_json = resp.json()

        if raw:
            return response_json

        image_bytes = self._extract_image_bytes(response_json)
        output_path = str(Path(output_path).resolve())
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_bytes(image_bytes)
        return output_path