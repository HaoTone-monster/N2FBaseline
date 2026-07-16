import ast
import json
import math
import random
import re
from pathlib import Path
from typing import Dict, List

from tqdm import tqdm

from ..base import register_tool, init_tool_instance


def _clean_json_text(text: str) -> str:
    text = text.strip()

    # 去掉 ```json ... ``` 代码块
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.S)
    if m:
        return m.group(1).strip()

    # 兜底：截取最外层 {...}
    l = text.find("{")
    r = text.rfind("}")
    if l != -1 and r != -1 and r > l:
        return text[l:r + 1].strip()

    return text


def _clean_list_text(text: str) -> str:
    text = text.strip()

    m = re.search(r"```(?:python|json)?\s*(\[.*\])\s*```", text, flags=re.S)
    if m:
        return m.group(1).strip()

    l = text.find("[")
    r = text.rfind("]")
    if l != -1 and r != -1 and r > l:
        return text[l:r + 1].strip()

    return text


def json_parse_outline(outline):
    try:
        outline = _clean_json_text(outline)
        outline = json.loads(outline)
        if not isinstance(outline, dict):
            return False
        if set(outline.keys()) != {"story_title", "story_outline"}:
            return False
        if not isinstance(outline["story_outline"], list):
            return False
        for chapter in outline["story_outline"]:
            if set(chapter.keys()) != {"chapter_title", "chapter_summary"}:
                return False
    except Exception:
        return False
    return True


def parse_pages_list(text: str) -> bool:
    try:
        text = _clean_list_text(text)
        pages = ast.literal_eval(text)
        if not isinstance(pages, list):
            return False
        for p in pages:
            if not isinstance(p, str):
                return False
        return True
    except Exception:
        return False


@register_tool("qa_outline_story_writer")
class QAOutlineStoryWriter:
    """
    改造成更贴近“小说忠实改编”的版本：
    1. 直接读取 novel_path 对应正文
    2. outline 阶段明确要求忠实改编
    3. pages 阶段继续携带 novel_text，避免只根据摘要自由扩写
    4. 对长小说自动增加章节数，便于生成更长视频
    """

    def __init__(self, cfg: Dict):
        self.cfg = cfg
        self.temperature = cfg.get("temperature", 0.2)
        self.max_conv_turns = cfg.get("max_conv_turns", 0)  # 这里基本不再使用问答链
        self.num_outline = cfg.get("num_outline", 8)
        self.llm_type = cfg.get("llm", "qwen")

        # 为长视频增加自适应 outline 数量
        self.adaptive_outline = cfg.get("adaptive_outline", True)
        self.min_outline = cfg.get("min_outline", 8)
        self.max_outline = cfg.get("max_outline", 16)

        # 每个章节展开成多少页
        self.pages_per_outline_min = cfg.get("pages_per_outline_min", 2)
        self.pages_per_outline_max = cfg.get("pages_per_outline_max", 4)

    def _read_novel_text(self, params: Dict) -> Dict:
        params = params.copy()

        if "novel_path" in params and params["novel_path"]:
            novel_text = Path(params["novel_path"]).read_text(
                encoding="utf-8",
                errors="ignore"
            )
            params["novel_text"] = novel_text

        return params

    def _infer_outline_count(self, novel_text: str) -> int:
        if not self.adaptive_outline:
            return self.num_outline

        text_len = len(novel_text.strip())

        # 粗略按字数估算长视频需要的段落数量
        # 你可以按自己数据再微调
        if text_len <= 3000:
            outline_num = max(self.num_outline, self.min_outline)
        else:
            outline_num = math.ceil(text_len / 1200)

        outline_num = max(outline_num, self.min_outline)
        outline_num = min(outline_num, self.max_outline)
        return outline_num

    def _build_outline_prompt(self, params: Dict, outline_num: int) -> str:
        prompt_payload = {
            "task": "Adapt the provided novel into a long-form storyboard/video outline.",
            "requirements": [
                "You must stay faithful to the original novel text.",
                "Do NOT invent major new plot lines, new endings, unrelated conflicts, or new central character relationships.",
                "Preserve chronology, key events, tone, and major emotional beats.",
                "If compression is needed, compress only secondary details, not the core story.",
                "Return valid JSON only.",
                f"Create exactly {outline_num} outline chapters.",
            ],
            "output_schema": {
                "story_title": "string",
                "story_outline": [
                    {
                        "chapter_title": "string",
                        "chapter_summary": "string"
                    }
                ]
            },
            "story_setting": {
                "main_role": params.get("main_role", ""),
                "scene": params.get("scene", ""),
                "novel_path": params.get("novel_path", ""),
            },
            "novel_text": params.get("novel_text", "")
        }
        return json.dumps(prompt_payload, ensure_ascii=False)

    def generate_outline(self, params):
        params = self._read_novel_text(params)

        novel_text = params.get("novel_text", "")
        if not novel_text.strip():
            raise ValueError("没有读取到 novel_text。请检查 novel_path 是否正确。")

        outline_num = self._infer_outline_count(novel_text)

        writer = init_tool_instance({
            "tool": self.llm_type,
            "cfg": {
                "system_prompt": (
                    "You are a professional novel adaptation planner. "
                    "Your job is to convert a user-provided novel into a faithful, long-form storyboard/video outline. "
                    "The novel text is the primary source of truth."
                ),
                "track_history": False
            }
        })

        writer_prompt = self._build_outline_prompt(params, outline_num)

        outline, success = writer.call(
            writer_prompt,
            success_check_fn=json_parse_outline,
            temperature=self.temperature
        )

        while success is False:
            print("[WARN] outline 不是合法 JSON，准备重试。raw =", repr(outline)[:500])
            outline, success = writer.call(
                writer_prompt,
                seed=random.randint(0, 100000),
                temperature=self.temperature,
                success_check_fn=json_parse_outline
            )

        outline = _clean_json_text(outline)
        outline = json.loads(outline)
        return outline, params

    def _build_chapter_prompt(self, params: Dict, all_pages: List[str], chapter: Dict) -> str:
        payload = {
            "task": "Expand the current outline chapter into multiple storyboard pages for a long video.",
            "requirements": [
                "Stay faithful to the original novel text.",
                "Do NOT invent major new events not supported by the novel.",
                "Pages should follow the current chapter and connect naturally with the completed story.",
                f"Generate between {self.pages_per_outline_min} and {self.pages_per_outline_max} pages for this chapter.",
                "Each page should be a concise but vivid scene description suitable for storyboard/video generation.",
                "Return a Python list of strings only."
            ],
            "novel_text": params.get("novel_text", ""),
            "completed_story": all_pages,
            "current_chapter": chapter
        }
        return json.dumps(payload, ensure_ascii=False)

    def generate_story_from_outline(self, outline, params):
        chapter_writer = init_tool_instance({
            "tool": self.llm_type,
            "cfg": {
                "system_prompt": (
                    "You are a faithful storyboard page writer. "
                    "Expand each chapter into multiple video/storyboard pages while continuously referring to the original novel text. "
                    "The original novel text is the highest-priority reference."
                ),
                "track_history": False
            }
        })

        all_pages = []
        for idx, chapter in enumerate(tqdm(outline["story_outline"])):
            prompt = self._build_chapter_prompt(params, all_pages, chapter)

            chapter_detail, success = chapter_writer.call(
                prompt,
                success_check_fn=parse_pages_list,
                temperature=self.temperature
            )

            while success is False:
                chapter_detail, success = chapter_writer.call(
                    prompt,
                    seed=random.randint(0, 100000),
                    temperature=self.temperature,
                    success_check_fn=parse_pages_list
                )

            chapter_detail = _clean_list_text(chapter_detail)
            pages = [page.strip() for page in ast.literal_eval(chapter_detail)]
            all_pages.extend(pages)

        return all_pages

    def call(self, params):
        outline, params = self.generate_outline(params)
        pages = self.generate_story_from_outline(outline, params)
        return pages