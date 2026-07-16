import os
from typing import Dict, Callable

from mm_story_agent.base import register_tool
from .gemini_client import GeminiClient


@register_tool("gemini")
class GeminiAgent:
    def __init__(self, config: Dict):
        self.system_prompt = config.get("system_prompt", None)
        self.track_history = config.get("track_history", False)

        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("未找到 GEMINI_API_KEY 或 GOOGLE_API_KEY")

        self.model_name = config.get("model_name", "gemini-3.1-pro-preview")
        self.client = GeminiClient(api_key=api_key, model=self.model_name)
        self.history = []

    def call(
        self,
        prompt: str,
        model_name: str = None,
        top_p: float = 0.95,
        temperature: float = 1.0,
        seed: int = 1,
        max_length: int = 4096,
        max_try: int = 5,
        success_check_fn: Callable = None,
    ):
        success_check_fn = success_check_fn or (lambda x: True)
        use_model = model_name or self.model_name

        last_response = ""
        success = False

        history = self.history if self.track_history else None

        for _ in range(max_try):
            try:
                # 这里直接复用你给的 GeminiClient.generate()
                response = self.client.generate(
                    prompt=prompt,
                    system_instruction=self.system_prompt,
                    history=history,
                    temperature=temperature,
                    top_p=top_p,
                    include_thinking=False,
                    raw=False,
                )
                last_response = response

                if response and success_check_fn(response):
                    success = True
                    if self.track_history:
                        self.history.append({"role": "user", "text": prompt})
                        self.history.append({"role": "assistant", "text": response})
                    break
            except Exception as e:
                last_response = str(e)

        if not self.track_history:
            self.history = []

        return last_response, success