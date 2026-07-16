import os
import asyncio
from typing import Any, List

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.prompt_values import PromptValue

from gemini_client import GeminiClient


class GeminiClientChatModel:
    """
    让自定义 GeminiClient 具备 LangChain 可接受的“callable model”接口：
    - 可以直接 .ainvoke(messages)
    - 可以参与链式调用：self.chat_model | parser
    - 更重要的是，可以参与：prompt_template | self.chat_model | parser

    关键点：
    LangChain 在处理 `prompt_template | model` 时，会对右侧对象执行 coerce_to_runnable(other)。
    只要 other 是一个“callable”，它就能被包装成 RunnableLambda。
    所以这里必须实现 __call__。
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-2.5-pro",
        max_workers: int = 1,
        retry_times: int = 8,
        retry_delay: float = 2.0,
        temperature: float = 0.7,
        top_p: float = 0.95,
        use_bearer_auth: bool = False,
        min_request_interval: float = 6.0,
        request_timeout: float = 1200.0,
    ):
        api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("未找到 GEMINI_API_KEY 或 GOOGLE_API_KEY，也没有在 yaml 里提供 api_key")

        self.client = GeminiClient(
            api_key=api_key,
            model=model,
            max_workers=max_workers,
            retry_times=retry_times,
            retry_delay=retry_delay,
            use_bearer_auth=use_bearer_auth,
            min_request_interval=min_request_interval,
            request_timeout=request_timeout,
        )
        self.temperature = temperature
        self.top_p = top_p

        # 文本请求串行化，避免 storyboard 分解阶段并发过高触发 429
        self._invoke_lock = asyncio.Lock()

    # ------------------------------------------------------------------ #
    #  关键：让对象本身成为 callable，供 LangChain coerce_to_runnable 使用
    # ------------------------------------------------------------------ #

    def __call__(self, input_data: Any, config: Any = None, **kwargs) -> AIMessage:
        return self.invoke(input_data, config=config, **kwargs)

    # ------------------------------------------------------------------ #
    #  消息解析
    # ------------------------------------------------------------------ #

    def _content_to_text(self, content: Any) -> str:
        if isinstance(content, str):
            return content

        if isinstance(content, list):
            texts = []
            for item in content:
                if isinstance(item, str):
                    texts.append(item)
                elif isinstance(item, dict):
                    if item.get("type") == "text":
                        texts.append(item.get("text", ""))
                    elif "text" in item:
                        texts.append(item["text"])
            return "\n".join([x for x in texts if x])

        return str(content)

    def _content_to_parts(self, content: Any) -> List[dict]:
        if isinstance(content, str):
            return [{"type": "text", "text": content}]

        if isinstance(content, list):
            parts: List[dict] = []
            for item in content:
                if isinstance(item, str):
                    parts.append({"type": "text", "text": item})
                elif isinstance(item, dict):
                    if item.get("type") == "text":
                        parts.append({"type": "text", "text": item.get("text", "")})
                    elif item.get("type") == "image_url":
                        parts.append({
                            "type": "data_url",
                            "url": item["image_url"]["url"],
                        })
                    elif "text" in item:
                        parts.append({"type": "text", "text": item["text"]})
                    else:
                        raise ValueError(f"Unsupported content item: {item}")
                else:
                    raise ValueError(f"Unsupported content item type: {type(item)}")
            return parts

        return [{"type": "text", "text": str(content)}]

    def _coerce_messages(self, input_data: Any) -> List[Any]:
        if isinstance(input_data, PromptValue):
            return input_data.to_messages()

        if hasattr(input_data, "to_messages"):
            return input_data.to_messages()

        if isinstance(input_data, str):
            return [HumanMessage(content=input_data)]

        if isinstance(input_data, list):
            normalized = []
            for item in input_data:
                if isinstance(item, BaseMessage):
                    normalized.append(item)
                elif isinstance(item, tuple) and len(item) == 2:
                    role, content = item
                    role = str(role).lower().strip()
                    if role == "system":
                        normalized.append(SystemMessage(content=content))
                    elif role in ("human", "user"):
                        normalized.append(HumanMessage(content=content))
                    elif role in ("assistant", "ai", "model"):
                        normalized.append(AIMessage(content=content))
                    else:
                        raise ValueError(f"Unsupported tuple role: {role}")
                else:
                    raise ValueError(f"Unsupported message item: {item}")
            return normalized

        raise ValueError(f"Unsupported input type for GeminiClientChatModel: {type(input_data)}")

    def _normalize_messages_for_client(self, messages: List[Any]):
        system_chunks: List[str] = []
        convo: List[dict] = []

        for msg in messages:
            if isinstance(msg, SystemMessage):
                system_chunks.append(self._content_to_text(msg.content))
            elif isinstance(msg, HumanMessage):
                convo.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                convo.append({"role": "assistant", "content": msg.content})
            else:
                role = getattr(msg, "type", None)
                content = getattr(msg, "content", None)
                if role == "system":
                    system_chunks.append(self._content_to_text(content))
                elif role in ("human", "user"):
                    convo.append({"role": "user", "content": content})
                elif role in ("assistant", "ai", "model"):
                    convo.append({"role": "assistant", "content": content})
                else:
                    raise ValueError(f"Unsupported message object: {msg}")

        system_instruction = "\n\n".join([x for x in system_chunks if x]).strip() or None

        last_user_idx = None
        for i in range(len(convo) - 1, -1, -1):
            if convo[i]["role"] == "user":
                last_user_idx = i
                break

        if last_user_idx is None:
            text = "\n".join(self._content_to_text(item["content"]) for item in convo).strip()
            parts = [{"type": "text", "text": text}]
            history = []
            return system_instruction, history, parts

        history = []
        for item in convo[:last_user_idx]:
            text = self._content_to_text(item["content"]).strip()
            if text:
                history.append({
                    "role": item["role"],
                    "text": text,
                })

        final_parts = self._content_to_parts(convo[last_user_idx]["content"])
        return system_instruction, history, final_parts

    # ------------------------------------------------------------------ #
    #  供 LangChain / 业务代码直接调用
    # ------------------------------------------------------------------ #

    def invoke(self, input_data: Any, config: Any = None, **kwargs) -> AIMessage:
        messages = self._coerce_messages(input_data)
        system_instruction, history, parts = self._normalize_messages_for_client(messages)

        text = self.client.generate_from_parts(
            parts=parts,
            system_instruction=system_instruction,
            history=history,
            temperature=self.temperature,
            top_p=self.top_p,
            raw=False,
        )
        return AIMessage(content=text)

    async def ainvoke(self, input_data: Any, config: Any = None, **kwargs) -> AIMessage:
        async with self._invoke_lock:
            return await asyncio.to_thread(self.invoke, input_data, config, **kwargs)