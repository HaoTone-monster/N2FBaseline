from typing import Dict, Callable
import os
import dashscope
from dashscope import Generation

from mm_story_agent.base import register_tool


@register_tool("qwen")
class QwenAgent:
    def __init__(self, config):
        self.system_prompt = config.get("system_prompt", None)
        self.track_history = config.get("track_history", False)

        # 这里一定要定义
        self.model_name = config.get("model_name", "qwen-plus")

        # 如果你想显式从配置读 key，也可以加；否则就走环境变量 DASHSCOPE_API_KEY
        self.api_key = config.get("api_key", None)

        self.history = []

    def _extract_text_from_response(self, response):
        try:
            if isinstance(response, str):
                return response

            if hasattr(response, "output") and hasattr(response.output, "text"):
                return response.output.text

            if isinstance(response, dict):
                if "output" in response and "text" in response["output"]:
                    return response["output"]["text"]

            if hasattr(response, "output") and hasattr(response.output, "choices"):
                choices = response.output.choices
                if choices and hasattr(choices[0], "message"):
                    msg = choices[0].message
                    if hasattr(msg, "content"):
                        content = msg.content
                        if isinstance(content, str):
                            return content
                        if isinstance(content, list) and len(content) > 0:
                            first = content[0]
                            if isinstance(first, dict) and "text" in first:
                                return first["text"]

            try:
                return response["output"]["choices"][0]["message"]["content"][0]["text"]
            except Exception:
                pass

        except Exception:
            pass

        return str(response)

    def call(
        self,
        prompt,
        model_name=None,
        top_p=0.8,
        temperature=0.8,
        seed=1,
        max_length=2048,
        max_try=5,
        success_check_fn=None,
    ):
        if model_name is None:
            model_name = self.model_name
        if success_check_fn is None:
            success_check_fn = lambda x: True

        last_text = ""

        for _ in range(max_try):
            response = Generation.call(
                model=model_name,
                prompt=prompt,
                top_p=top_p,
                temperature=temperature,
                seed=seed,
                max_tokens=max_length,
                api_key=self.api_key,
            )

            text = self._extract_text_from_response(response)
            last_text = text

            if success_check_fn(text):
                return text, True

        return last_text, False