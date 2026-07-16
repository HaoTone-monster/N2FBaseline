import requests
import base64
import mimetypes
import re
import json
from pathlib import Path
from typing import Optional, List, Any
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import time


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
    result: Optional[str | dict] = None
    error: Optional[Exception] = None
    elapsed: float = 0.0

    @property
    def success(self) -> bool:
        return self.error is None


class GeminiClient:
    BASE_URL = "https://api.qingyuntop.top"
    API_PATH = "/v1beta/models/{model}:generateContent"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-pro",
        max_workers: int = 1,
        retry_times: int = 8,
        retry_delay: float = 2.0,
        use_bearer_auth: bool = False,
        min_request_interval: float = 6.0,
        request_timeout: float = 1200.0,
        print_payload_on_error: bool = True,
    ):
        self.api_key = api_key
        self.model = model
        self.max_workers = max_workers
        self.retry_times = retry_times
        self.retry_delay = retry_delay
        self.use_bearer_auth = use_bearer_auth
        self.min_request_interval = float(min_request_interval)
        self.request_timeout = float(request_timeout)
        self.print_payload_on_error = bool(print_payload_on_error)

        self._local = threading.local()

        self._base_headers = {
            "Content-Type": "application/json",
        }
        if self.use_bearer_auth:
            self._base_headers["Authorization"] = f"Bearer {self.api_key}"

        # 全局节流
        self._throttle_lock = threading.Lock()
        self._last_request_ts = 0.0

    # ------------------------------------------------------------------ #
    # Session / 基础工具
    # ------------------------------------------------------------------ #

    def _get_session(self) -> requests.Session:
        if not hasattr(self._local, "session"):
            session = requests.Session()
            session.headers.update(self._base_headers)
            self._local.session = session
        return self._local.session

    def _get_url(self, model: Optional[str] = None) -> str:
        model = model or self.model
        path = self.API_PATH.format(model=model)
        return f"{self.BASE_URL}{path}?key={self.api_key}"

    def _wait_for_turn(self):
        with self._throttle_lock:
            now = time.monotonic()
            wait_time = self.min_request_interval - (now - self._last_request_ts)
            if wait_time > 0:
                time.sleep(wait_time)
            self._last_request_ts = time.monotonic()

    @staticmethod
    def _safe_error_text(resp: requests.Response) -> str:
        try:
            text = resp.text
            if len(text) > 1000:
                text = text[:1000] + "..."
            return text
        except Exception:
            return "<no response text>"

    @staticmethod
    def _mask_api_key(text: str) -> str:
        if not text:
            return text
        # 简单掩码，避免把 key 打满控制台
        return re.sub(r"(sk-[A-Za-z0-9_-]{6})[A-Za-z0-9_-]+", r"\1***", text)

    # ------------------------------------------------------------------ #
    # Debug 打印：只打印文字和媒体摘要，不打印大段 base64
    # ------------------------------------------------------------------ #

    def _summarize_history_for_debug(self, history: Optional[list]) -> list:
        result = []
        for item in (history or []):
            result.append({
                "role": item.get("role"),
                "text": item.get("text", ""),
            })
        return result

    def _summarize_part_for_debug(self, part: dict) -> dict:
        """
        这里只做摘要打印，避免把整段 base64 打爆控制台。
        """
        if "text" in part:
            return {
                "type": "text",
                "text": part["text"],
            }

        inline_data = part.get("inline_data") or part.get("inlineData")
        if inline_data:
            data = inline_data.get("data", "")
            return {
                "type": "inline_data",
                "mime_type": inline_data.get("mime_type") or inline_data.get("mimeType"),
                "base64_length": len(data) if isinstance(data, str) else None,
            }

        # generate_from_parts 传进来的原始 part 可能长这样
        ptype = part.get("type")
        if ptype == "text":
            return {
                "type": "text",
                "text": part.get("text", ""),
            }
        if ptype == "local_file":
            return {
                "type": "local_file",
                "path": part.get("path"),
            }
        if ptype == "data_url":
            url = part.get("url", "")
            mime_match = re.match(r"^data:(.*?);base64,", url)
            return {
                "type": "data_url",
                "mime_type": mime_match.group(1) if mime_match else "unknown",
                "url_prefix": url[:80] + ("..." if len(url) > 80 else ""),
            }
        if ptype == "inline_data":
            data = part.get("data", "")
            return {
                "type": "inline_data",
                "mime_type": part.get("mime_type"),
                "base64_length": len(data) if isinstance(data, str) else None,
            }

        return {
            "type": "unknown",
            "repr": str(part)[:500],
        }

    def _print_error_context(
        self,
        *,
        error_stage: str,
        model: Optional[str],
        debug_context: Optional[dict],
        response_text: Optional[str] = None,
        exception: Optional[Exception] = None,
    ):
        if not self.print_payload_on_error:
            return

        print("\n" + "=" * 120)
        print("[GeminiClient] 请求失败，开始打印本次发送给 Gemini 的内容")
        print(f"[GeminiClient] stage = {error_stage}")
        print(f"[GeminiClient] model = {model or self.model}")
        print(f"[GeminiClient] url   = {self._mask_api_key(self._get_url(model=model))}")

        if response_text:
            print("\n[GeminiClient] response_text:")
            print(self._mask_api_key(response_text))

        if exception is not None:
            print("\n[GeminiClient] exception:")
            print(repr(exception))

        if debug_context:
            print("\n[GeminiClient] debug_context:")
            try:
                print(
                    json.dumps(
                        debug_context,
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            except Exception:
                print(str(debug_context))

        print("=" * 120 + "\n")

    # ------------------------------------------------------------------ #
    # 请求发送
    # ------------------------------------------------------------------ #

    def _post(self, payload: dict, model: Optional[str] = None, debug_context: Optional[dict] = None) -> dict:
        session = self._get_session()
        last_error = None

        for attempt in range(1, self.retry_times + 1):
            self._wait_for_turn()
            try:
                response = session.post(
                    self._get_url(model=model),
                    json=payload,
                    timeout=self.request_timeout,
                )

                if response.status_code == 429:
                    retry_after = response.headers.get("Retry-After")
                    try:
                        retry_after = float(retry_after) if retry_after else None
                    except Exception:
                        retry_after = None

                    wait = retry_after if retry_after is not None else self.retry_delay * (2 ** (attempt - 1))
                    last_error = requests.exceptions.HTTPError(
                        f"429 Too Many Requests: {self._safe_error_text(response)}",
                        response=response,
                    )

                    if attempt < self.retry_times:
                        print(f"[GeminiClient] 429，等待 {wait:.1f}s 后重试 ({attempt}/{self.retry_times})")
                        time.sleep(wait)
                        continue

                    self._print_error_context(
                        error_stage="http_429",
                        model=model,
                        debug_context=debug_context,
                        response_text=self._safe_error_text(response),
                        exception=last_error,
                    )
                    response.raise_for_status()

                if 500 <= response.status_code < 600:
                    wait = self.retry_delay * (2 ** (attempt - 1))
                    last_error = requests.exceptions.HTTPError(
                        f"{response.status_code} Server Error: {self._safe_error_text(response)}",
                        response=response,
                    )

                    if attempt < self.retry_times:
                        print(f"[GeminiClient] {response.status_code}，等待 {wait:.1f}s 后重试 ({attempt}/{self.retry_times})")
                        time.sleep(wait)
                        continue

                    self._print_error_context(
                        error_stage=f"http_{response.status_code}",
                        model=model,
                        debug_context=debug_context,
                        response_text=self._safe_error_text(response),
                        exception=last_error,
                    )
                    response.raise_for_status()

                if 400 <= response.status_code < 500:
                    err = requests.exceptions.HTTPError(
                        f"{response.status_code} Client Error: {self._safe_error_text(response)}",
                        response=response,
                    )
                    self._print_error_context(
                        error_stage=f"http_{response.status_code}",
                        model=model,
                        debug_context=debug_context,
                        response_text=self._safe_error_text(response),
                        exception=err,
                    )
                    response.raise_for_status()

                response.raise_for_status()
                return response.json()

            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
                last_error = e
                if attempt < self.retry_times:
                    wait = self.retry_delay * (2 ** (attempt - 1))
                    print(f"[GeminiClient] 网络错误，等待 {wait:.1f}s 后重试 ({attempt}/{self.retry_times})，原因: {e}")
                    time.sleep(wait)
                    continue

                self._print_error_context(
                    error_stage="network_error",
                    model=model,
                    debug_context=debug_context,
                    exception=e,
                )
                raise

            except requests.exceptions.HTTPError as e:
                # 这里大多数情况下前面已经 print 过了；保底再打一次
                self._print_error_context(
                    error_stage="http_error",
                    model=model,
                    debug_context=debug_context,
                    exception=e,
                )
                raise

        if last_error is not None:
            self._print_error_context(
                error_stage="post_failed",
                model=model,
                debug_context=debug_context,
                exception=last_error,
            )
            raise last_error

        raise RuntimeError("Unexpected error in _post()")

    # ------------------------------------------------------------------ #
    # 文本 / 多模态解析工具
    # ------------------------------------------------------------------ #

    @staticmethod
    def _extract_text(response: dict) -> str:
        try:
            parts = response["candidates"][0]["content"]["parts"]
            texts = [
                p["text"]
                for p in parts
                if "text" in p and not p.get("thought", False)
            ]
            return "\n".join(texts).strip()
        except (KeyError, IndexError) as e:
            raise ValueError(f"解析响应失败: {e}\n原始响应: {response}")

    @staticmethod
    def _to_base64(source: str, is_url: bool) -> str:
        if is_url:
            resp = requests.get(source, timeout=120)
            resp.raise_for_status()
            return base64.b64encode(resp.content).decode("utf-8")
        elif Path(source).is_file():
            with open(source, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")
        else:
            return source

    @staticmethod
    def _guess_mime_type(path: str, default: str = "application/octet-stream") -> str:
        mime, _ = mimetypes.guess_type(path)
        return mime or default

    @staticmethod
    def _normalize_history_role(role: str) -> str:
        role = (role or "").lower().strip()
        if role in ("assistant", "model", "ai"):
            return "model"
        return "user"

    def _file_to_inline_part(self, path: str) -> dict:
        return {
            "inline_data": {
                "mime_type": self._guess_mime_type(path),
                "data": self._to_base64(path, False),
            }
        }

    @staticmethod
    def _data_url_to_inline_part(url: str) -> dict:
        m = re.match(r"^data:(.*?);base64,(.*)$", url)
        if not m:
            raise ValueError(f"Invalid data URL: {url[:80]}")
        mime_type, data = m.group(1), m.group(2)
        return {
            "inline_data": {
                "mime_type": mime_type,
                "data": data,
            }
        }

    @staticmethod
    def _extract_first_image_bytes(response: dict) -> bytes:
        candidates = response.get("candidates", [])
        for cand in candidates:
            parts = cand.get("content", {}).get("parts", [])
            for part in parts:
                inline_data = part.get("inline_data") or part.get("inlineData")
                if inline_data and "data" in inline_data:
                    return base64.b64decode(inline_data["data"])
        raise ValueError(f"响应中没有找到图片数据，原始响应: {response}")

    # ------------------------------------------------------------------ #
    # 多 part 形式请求
    # ------------------------------------------------------------------ #

    def generate_from_parts(
        self,
        parts: List[dict],
        system_instruction: Optional[str] = None,
        history: Optional[list] = None,
        temperature: float = 1.0,
        top_p: float = 0.95,
        include_thinking: bool = False,
        thinking_budget: int = 32768,
        raw: bool = False,
        model: Optional[str] = None,
    ) -> str | dict:
        normalized_parts = []

        for p in parts:
            ptype = p.get("type")
            if ptype == "text":
                normalized_parts.append({"text": p["text"]})
            elif ptype == "inline_data":
                normalized_parts.append({
                    "inline_data": {
                        "mime_type": p["mime_type"],
                        "data": p["data"],
                    }
                })
            elif ptype == "local_file":
                normalized_parts.append(self._file_to_inline_part(p["path"]))
            elif ptype == "data_url":
                normalized_parts.append(self._data_url_to_inline_part(p["url"]))
            else:
                raise ValueError(f"Unsupported part type: {ptype}")

        contents = []
        if history:
            for item in history:
                role = self._normalize_history_role(item.get("role", "user"))
                text = item.get("text", "")
                contents.append({
                    "role": role,
                    "parts": [{"text": text}],
                })

        contents.append({"role": "user", "parts": normalized_parts})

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
            payload["systemInstruction"] = {
                "parts": [{"text": system_instruction}]
            }

        debug_context = {
            "model": model or self.model,
            "system_instruction": system_instruction,
            "history": self._summarize_history_for_debug(history),
            "parts": [self._summarize_part_for_debug(p) for p in parts],
            "temperature": temperature,
            "top_p": top_p,
            "include_thinking": include_thinking,
            "thinking_budget": thinking_budget,
        }

        response = self._post(payload, model=model, debug_context=debug_context)

        try:
            return response if raw else self._extract_text(response)
        except Exception as e:
            self._print_error_context(
                error_stage="response_parse_error",
                model=model,
                debug_context=debug_context,
                exception=e,
            )
            raise

    def generate_first_image_bytes(
        self,
        prompt: str,
        input_images: Optional[List[str]] = None,
        system_instruction: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> bytes:
        parts: List[dict] = []

        for image_path in (input_images or []):
            if image_path and Path(image_path).exists():
                parts.append({"type": "local_file", "path": image_path})

        parts.append({"type": "text", "text": prompt})

        response = self.generate_from_parts(
            parts=parts,
            system_instruction=system_instruction,
            temperature=temperature,
            top_p=top_p,
            raw=True,
            model=model,
        )
        return self._extract_first_image_bytes(response)

    def save_first_image(
        self,
        prompt: str,
        save_path: str,
        model: Optional[str] = None,
        input_images: Optional[List[str]] = None,
        system_instruction: Optional[str] = None,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> str:
        image_bytes = self.generate_first_image_bytes(
            prompt=prompt,
            input_images=input_images,
            system_instruction=system_instruction,
            model=model,
            temperature=temperature,
            top_p=top_p,
        )
        save_path = str(Path(save_path).resolve())
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "wb") as f:
            f.write(image_bytes)
        return save_path

    # ------------------------------------------------------------------ #
    # 单次 generate
    # ------------------------------------------------------------------ #

    def _generate_with_retry(self, task: TextGenerationTask) -> str | dict:
        last_error: Optional[Exception] = None
        for attempt in range(1, self.retry_times + 1):
            try:
                return self.generate(**task.__dict__ | {"task_id": None})
            except Exception as e:
                last_error = e
                if attempt < self.retry_times:
                    wait = self.retry_delay * (2 ** (attempt - 1))
                    print(
                        f"[重试] task_id={task.task_id}  "
                        f"第 {attempt}/{self.retry_times} 次失败，"
                        f"{wait:.1f}s 后重试。原因: {e}"
                    )
                    time.sleep(wait)
        raise last_error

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
    ) -> str | dict:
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
                role = self._normalize_history_role(item.get("role", "user"))
                contents.append({
                    "role": role,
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
            payload["systemInstruction"] = {
                "parts": [{"text": system_instruction}]
            }

        debug_context = {
            "model": self.model,
            "system_instruction": system_instruction,
            "history": self._summarize_history_for_debug(history),
            "parts": [self._summarize_part_for_debug(p) for p in parts],
            "temperature": temperature,
            "top_p": top_p,
            "include_thinking": include_thinking,
            "thinking_budget": thinking_budget,
        }

        response = self._post(payload, debug_context=debug_context)

        try:
            return response if raw else self._extract_text(response)
        except Exception as e:
            self._print_error_context(
                error_stage="response_parse_error",
                model=self.model,
                debug_context=debug_context,
                exception=e,
            )
            raise

    # ------------------------------------------------------------------ #
    # 批量
    # ------------------------------------------------------------------ #

    def generate_batch(
        self,
        tasks: List[TextGenerationTask],
        max_workers: Optional[int] = None,
        show_progress: bool = True,
        raise_on_error: bool = False,
    ) -> List[BatchResult]:
        for i, task in enumerate(tasks):
            if task.task_id is None:
                task.task_id = str(i)

        workers = max_workers or self.max_workers
        total = len(tasks)
        results: dict[str, BatchResult] = {}
        completed_count = 0
        lock = threading.Lock()

        def _run_task(task: TextGenerationTask) -> BatchResult:
            t_start = time.perf_counter()
            try:
                result = self._generate_with_retry(task)
                return BatchResult(
                    task_id=task.task_id,
                    result=result,
                    elapsed=time.perf_counter() - t_start,
                )
            except Exception as e:
                return BatchResult(
                    task_id=task.task_id,
                    error=e,
                    elapsed=time.perf_counter() - t_start,
                )

        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_task = {executor.submit(_run_task, t): t for t in tasks}

            for future in as_completed(future_to_task):
                batch_result = future.result()

                if raise_on_error and not batch_result.success:
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise batch_result.error

                results[batch_result.task_id] = batch_result

                if show_progress:
                    with lock:
                        completed_count += 1
                        status = "✓" if batch_result.success else "✗"
                        print(
                            f"[{status}] task_id={batch_result.task_id:>6}  "
                            f"耗时={batch_result.elapsed:.2f}s  "
                            f"进度={completed_count}/{total}"
                            + (f"  错误: {batch_result.error}" if not batch_result.success else "")
                        )

        return [results[task.task_id] for task in tasks]

    def generate_batch_simple(
        self,
        prompts: List[str],
        max_workers: Optional[int] = None,
        show_progress: bool = True,
        **common_kwargs,
    ) -> List[BatchResult]:
        tasks = [
            TextGenerationTask(prompt=p, task_id=str(i), **common_kwargs)
            for i, p in enumerate(prompts)
        ]
        return self.generate_batch(tasks, max_workers=max_workers, show_progress=show_progress)