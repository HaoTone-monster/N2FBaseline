import json
import os
from typing import Any, Dict, List, Optional

from openai import OpenAI
from gemini_client import GeminiClient


class BaseAgent:
    def __init__(self, llm_type, system_prompt="", use_history=True, temp=0, top_p=1):
        self.use_history = use_history
        self.llm_type = llm_type
        self.streaming = False
        self.client = None
        self.gemini_model = None

        if llm_type == "gpt4-o":
            self.client = OpenAI()
        elif llm_type == "deepseek-r1":
            self.client = OpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            )
            self.streaming = True
        elif llm_type == "deepseek-v3":
            self.client = OpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            )
            self.streaming = True
        elif llm_type in {"gemini", "gemini-2.5-pro", "gemini-2.5-pro-preview", "gemini-3.1-pro-preview"}:
            api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError(
                    "GEMINI_API_KEY or GOOGLE_API_KEY is not set. "
                    "Please export your Gemini API key first."
                )
            self.gemini_model = "gemini-3.1-pro-preview" if llm_type == "gemini" else llm_type
            self.client = GeminiClient(api_key=api_key, model=self.gemini_model)
        else:
            self.client = OpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            )

        self.system = system_prompt
        self.temp = temp
        self.top_p = top_p
        self.input_tokens_count = 0
        self.output_tokens_count = 0
        self.messages = []
        if self.system:
            self.messages.append({"role": "system", "content": system_prompt})

    def __call__(self, message, parse=False):
        self.messages.append({"role": "user", "content": message})
        result = self.generate(message, parse)
        self.messages.append({"role": "assistant", "content": result})

        print(result)
        if parse:
            try:
                result = self.parse_json(result)
            except Exception as exc:
                raise Exception(f"Failed to parse model response as JSON. Raw response:\n{result}") from exc

        return result

    def generate(self, message, json_format):
        if self.use_history:
            input_messages = self.messages
        else:
            input_messages = [
                {"role": "system", "content": self.system},
                {"role": "user", "content": message},
            ]

        if self.llm_type in {"gemini", "gemini-2.5-pro", "gemini-2.5-pro-preview", "gemini-3.1-pro-preview"}:
            return self._generate_with_gemini(input_messages, message, json_format)

        if self.llm_type == "gpt4-o":
            if json_format:
                response = self.client.chat.completions.create(
                    model="gpt-4o-2024-08-06",
                    messages=input_messages,
                    temperature=self.temp,
                    top_p=self.top_p,
                    response_format={"type": "json_object"},
                )
            else:
                response = self.client.chat.completions.create(
                    model="gpt-4o-2024-08-06",
                    messages=input_messages,
                    temperature=self.temp,
                    top_p=self.top_p,
                )
        elif self.llm_type == "deepseek-r1":
            if not self.streaming:
                response = self.client.chat.completions.create(
                    model="deepseek-r1",
                    messages=input_messages,
                )
            else:
                reasoning_content = ""
                answer_content = ""
                is_answering = False

                completion = self.client.chat.completions.create(
                    model="deepseek-r1",
                    messages=input_messages,
                    stream=True,
                )
                for chunk in completion:
                    if not chunk.choices:
                        print("\nUsage:")
                        print(chunk.usage)
                    else:
                        delta = chunk.choices[0].delta
                        if hasattr(delta, "reasoning_content") and delta.reasoning_content is not None:
                            print(delta.reasoning_content, end="", flush=True)
                            reasoning_content += delta.reasoning_content
                        else:
                            if delta.content != "" and is_answering is False:
                                is_answering = True
                            print(delta.content, end="", flush=True)
                            answer_content += delta.content
                return answer_content
        elif self.llm_type == "deepseek-v3":
            if not self.streaming:
                response = self.client.chat.completions.create(
                    model="deepseek-v3",
                    messages=input_messages,
                )
            else:
                reasoning_content = ""
                answer_content = ""
                is_answering = False

                completion = self.client.chat.completions.create(
                    model="deepseek-v3",
                    messages=input_messages,
                    stream=True,
                )
                for chunk in completion:
                    if not chunk.choices:
                        print("\nUsage:")
                        print(chunk.usage)
                    else:
                        delta = chunk.choices[0].delta
                        if hasattr(delta, "reasoning_content") and delta.reasoning_content is not None:
                            print(delta.reasoning_content, end="", flush=True)
                            reasoning_content += delta.reasoning_content
                        else:
                            if delta.content != "" and is_answering is False:
                                is_answering = True
                            print(delta.content, end="", flush=True)
                            answer_content += delta.content
                return answer_content
        else:
            response = self.client.chat.completions.create(
                model=self.llm_type,
                messages=input_messages,
            )

        self.update_tokens_count(response)
        return response.choices[0].message.content

    def _generate_with_gemini(self, input_messages: List[Dict[str, str]], message: str, json_format: bool) -> str:
        system_instruction = None
        history = []

        for idx, item in enumerate(input_messages):
            role = item.get("role", "user")
            content = item.get("content", "")
            if role == "system":
                system_instruction = content
                continue

            if idx == len(input_messages) - 1 and role == "user":
                continue

            history.append(
                {
                    "role": self._convert_role_for_gemini(role),
                    "text": content,
                }
            )

        prompt = message
        if json_format:
            prompt = (
                f"{message}\n\n"
                "Return ONLY valid JSON. Do not wrap the answer in markdown fences. "
                "Do not add any explanation before or after the JSON."
            )

        response = self.client.generate(
            prompt=prompt,
            system_instruction=system_instruction,
            history=history if history else None,
            temperature=self.temp,
            top_p=self.top_p,
            include_thinking=False,
            raw=False,
        )
        return response

    @staticmethod
    def _convert_role_for_gemini(role: str) -> str:
        if role == "assistant":
            return "model"
        if role in {"user", "model"}:
            return role
        return "user"

    def parse_json(self, response):
        if not isinstance(response, str):
            return response

        cleaned = response.strip()
        cleaned = cleaned.replace("```json", "").replace("```JSON", "").replace("```", "").strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        start_obj = cleaned.find("{")
        end_obj = cleaned.rfind("}")
        if start_obj != -1 and end_obj != -1 and end_obj > start_obj:
            candidate = cleaned[start_obj : end_obj + 1]
            return json.loads(candidate)

        start_arr = cleaned.find("[")
        end_arr = cleaned.rfind("]")
        if start_arr != -1 and end_arr != -1 and end_arr > start_arr:
            candidate = cleaned[start_arr : end_arr + 1]
            return json.loads(candidate)

        raise json.JSONDecodeError("No valid JSON object found in response", cleaned, 0)

    def add(self, message: dict):
        self.messages.append(message)

    def update_tokens_count(self, response):
        if not hasattr(response, "usage") or response.usage is None:
            return
        if hasattr(response.usage, "prompt_tokens"):
            self.input_tokens_count += response.usage.prompt_tokens
        if hasattr(response.usage, "completion_tokens"):
            self.output_tokens_count += response.usage.completion_tokens

    def show_usage(self):
        print(
            f"Total input tokens used: {self.input_tokens_count}\n"
            f"Total output tokens used: {self.output_tokens_count}"
        )
