#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
根据小说文本，自动生成 MovieAgent 所需输入数据：
1. script_synopsis.json
2. character_list/<角色名>/best.png

改动说明：
- script_synopsis.json 里的 MovieScript 不再写“总结后的梗概”
- 而是直接写入小说原文
- 角色信息仍然通过 Gemini 进行提取和总结

调用 Gemini 的方式使用 generateContent 风格接口。
- 文本：generateContent + text model
- 图片：generateContent + image model，返回 inlineData

用法示例：
    export GEMINI_API_KEY="你的key"

    python generate_movieagent_inputs_rawscript.py \
        --novel /path/to/novel.txt \
        --output-dir /path/to/output
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests


DEFAULT_BASE_URL = "https://api.zhizengzeng.com/google/v1beta"
DEFAULT_TEXT_MODEL = "gemini-3.1-pro-preview"
DEFAULT_IMAGE_MODEL = "gemini-3.1-flash-image-preview"
DEFAULT_TIMEOUT = 300
CHUNK_CHARS = 24000


def read_text_file(path: Path) -> str:
    encodings = ["utf-8", "utf-8-sig", "gb18030", "gbk"]
    last_exc: Optional[Exception] = None
    for enc in encodings:
        try:
            return path.read_text(encoding=enc)
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(f"读取文件失败: {path}\n最后错误: {last_exc}")


def slugify_name(name: str) -> str:
    name = name.strip()
    name = re.sub(r"[\\/:*?\"<>|]+", "_", name)
    name = re.sub(r"\s+", "_", name)
    return name or "unknown_character"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def extract_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()

    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.S)
    if fenced:
        text = fenced.group(1).strip()
    else:
        raw = re.search(r"(\{.*\})", text, flags=re.S)
        if raw:
            text = raw.group(1).strip()

    return json.loads(text)


class GeminiClient:
    def __init__(self, api_key: str, base_url: str = DEFAULT_BASE_URL, timeout: int = DEFAULT_TIMEOUT):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def _url(self, model: str) -> str:
        return f"{self.base_url}/models/{model}:generateContent?key={self.api_key}"

    def generate_text(self, model: str, prompt: str, max_retries: int = 3) -> str:
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt}
                    ]
                }
            ]
        }

        last_err: Optional[str] = None
        for attempt in range(1, max_retries + 1):
            try:
                resp = self.session.post(
                    self._url(model),
                    headers={"Content-Type": "application/json"},
                    json=payload,
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                data = resp.json()

                texts: List[str] = []
                for cand in data.get("candidates", []):
                    content = cand.get("content", {})
                    for part in content.get("parts", []):
                        if part.get("text"):
                            texts.append(part["text"])

                if texts:
                    return "\n".join(texts).strip()

                raise RuntimeError(f"文本返回为空: {data}")
            except Exception as exc:
                last_err = repr(exc)
                if attempt < max_retries:
                    time.sleep(2 * attempt)
                else:
                    raise RuntimeError(f"Gemini 文本调用失败: {last_err}") from exc

        raise RuntimeError(f"Gemini 文本调用失败: {last_err}")

    def generate_image(self, model: str, prompt: str, max_retries: int = 3) -> bytes:
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt}
                    ]
                }
            ],
            "generationConfig": {
                "responseModalities": ["TEXT", "IMAGE"]
            }
        }

        last_err: Optional[str] = None
        for attempt in range(1, max_retries + 1):
            try:
                resp = self.session.post(
                    self._url(model),
                    headers={"Content-Type": "application/json"},
                    json=payload,
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                data = resp.json()

                for cand in data.get("candidates", []):
                    content = cand.get("content", {})
                    for part in content.get("parts", []):
                        inline = part.get("inlineData") or part.get("inline_data")
                        if inline and inline.get("data"):
                            return base64.b64decode(inline["data"])

                raise RuntimeError(f"图片返回为空: {data}")
            except Exception as exc:
                last_err = repr(exc)
                if attempt < max_retries:
                    time.sleep(2 * attempt)
                else:
                    raise RuntimeError(f"Gemini 图片调用失败: {last_err}") from exc

        raise RuntimeError(f"Gemini 图片调用失败: {last_err}")


def chunk_text(text: str, chunk_chars: int = CHUNK_CHARS) -> List[str]:
    text = text.strip()
    if len(text) <= chunk_chars:
        return [text]

    chunks: List[str] = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + chunk_chars, n)
        if end < n:
            split_points = [
                text.rfind("\n\n", start, end),
                text.rfind("\n", start, end),
                text.rfind("。", start, end),
                text.rfind(".", start, end),
            ]
            split = max(split_points)
            if split > start + 1000:
                end = split + 1
        chunks.append(text[start:end].strip())
        start = end

    return [c for c in chunks if c]


def summarize_chunk_for_characters(
    client: GeminiClient,
    model: str,
    chunk_text_value: str,
    idx: int,
    total: int
) -> str:
    prompt = f"""
你是一个严谨的小说人物分析助手。
下面是一部长篇小说的第 {idx}/{total} 段内容。请你只为“角色提取和角色设定”做准备，输出一个紧凑但信息完整的摘要，重点保留：

1. 这一段中出现或被提及的重要人物
2. 人物身份、年龄感、外貌、服装、气质
3. 人物之间的关系
4. 人物在剧情中的作用
5. 适合视觉化呈现的人物特征

不要重点总结剧情，不要写长篇故事梗概。
不要输出JSON，直接输出结构化中文摘要即可。

小说片段：
{chunk_text_value}
""".strip()

    return client.generate_text(model=model, prompt=prompt)


def build_character_data(client: GeminiClient, model: str, novel_text: str) -> Dict[str, Any]:
    chunks = chunk_text(novel_text)

    if len(chunks) == 1:
        source_text = chunks[0]
    else:
        summaries = []
        for i, ch in enumerate(chunks, start=1):
            print(f"[角色摘要] 正在处理分块 {i}/{len(chunks)} ...")
            summaries.append(summarize_chunk_for_characters(client, model, ch, i, len(chunks)))
        source_text = "\n\n".join(
            f"【角色摘要 {i}】\n{summary}" for i, summary in enumerate(summaries, start=1)
        )

    prompt = f"""
你现在要从小说中提取 MovieAgent 所需的角色数据，并同时产出角色形象图生成提示词。

请严格输出 JSON 对象，不要输出任何解释，不要使用 markdown 代码块。

输出格式必须严格为：
{{
  "Character": ["角色1", "角色2"],
  "CharacterProfiles": [
    {{
      "name": "角色1",
      "role": "角色定位",
      "appearance": "外貌描述",
      "personality": "性格描述",
      "era": "时代背景",
      "outfit": "服装描述",
      "image_prompt": "用于生成该角色 best.png 的详细英文提示词"
    }}
  ]
}}

要求：
1. Character 中只保留主要角色，通常 2-8 个。
2. CharacterProfiles.name 必须与 Character 中的名字完全一致。
3. image_prompt 必须适合动画吉卜力风格角色定妆照生成，建议包含：
   - anime-style faces
   - anime-style eyes
   - clean cel-shading
   - stylized line art
   - consistent animated-film character design
4. 不要再总结完整剧情，只专注人物提取和人物视觉设定。
5. 除 JSON 外不要输出任何别的内容。

小说人物信息如下：
{source_text}
""".strip()

    text = client.generate_text(model=model, prompt=prompt)
    result = extract_json_object(text)

    if "Character" not in result or "CharacterProfiles" not in result:
        raise RuntimeError(f"Gemini 返回 JSON 缺少必要字段: {result}")

    character_names = result["Character"]
    profile_names = [x["name"] for x in result["CharacterProfiles"]]

    missing = [name for name in character_names if name not in profile_names]
    if missing:
        raise RuntimeError(f"以下角色在 CharacterProfiles 中缺失: {missing}")

    return result


def save_script_synopsis(output_dir: Path, movie_script_raw: str, character_names: List[str]) -> Path:
    synopsis = {
        "MovieScript": movie_script_raw,
        "Character": character_names,
    }
    out_path = output_dir / "script_synopsis.json"
    out_path.write_text(json.dumps(synopsis, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def save_character_profiles(output_dir: Path, profiles: List[Dict[str, Any]]) -> Path:
    out_path = output_dir / "character_profiles.json"
    out_path.write_text(
        json.dumps(profiles, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out_path


def generate_character_images(
    client: GeminiClient,
    image_model: str,
    output_dir: Path,
    profiles: List[Dict[str, Any]],
) -> None:
    character_root = output_dir / "character_list"
    ensure_dir(character_root)

    for idx, profile in enumerate(profiles, start=1):
        name = str(profile["name"]).strip()
        image_prompt = str(profile["image_prompt"]).strip()

        safe_name = slugify_name(name)
        char_dir = character_root / safe_name
        ensure_dir(char_dir)

        prompt_txt = char_dir / "prompt.txt"
        prompt_txt.write_text(image_prompt, encoding="utf-8")

        out_img = char_dir / "best.png"

        print(f"[图片] ({idx}/{len(profiles)}) 生成角色图: {name}")
        image_bytes = client.generate_image(model=image_model, prompt=image_prompt)
        out_img.write_bytes(image_bytes)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="用 Gemini 生成 MovieAgent 输入数据（MovieScript 直接写小说原文）")
    parser.add_argument("--novel", type=str, required=True, help="小说文本文件路径")
    parser.add_argument("--output-dir", type=str, required=True, help="输出目录")
    parser.add_argument("--base-url", type=str, default=DEFAULT_BASE_URL, help="Gemini 接口基础地址")
    parser.add_argument("--text-model", type=str, default=DEFAULT_TEXT_MODEL, help="文本模型名")
    parser.add_argument("--image-model", type=str, default=DEFAULT_IMAGE_MODEL, help="图像模型名")
    parser.add_argument("--api-key", type=str, default=None, help="可选，直接传 API Key；默认读 GEMINI_API_KEY")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    api_key = args.api_key or os.environ.get("API_KEY")
    if not api_key:
        raise RuntimeError(
            "没有找到 API Key。请设置环境变量 GEMINI_API_KEY，或者通过 --api-key 传入。"
        )

    novel_path = Path(args.novel).resolve()
    output_dir = Path(args.output_dir).resolve()

    if not novel_path.exists():
        raise FileNotFoundError(f"小说文件不存在: {novel_path}")

    ensure_dir(output_dir)

    print("[读取] 正在读取小说文件...")
    novel_text = read_text_file(novel_path)

    client = GeminiClient(
        api_key=api_key,
        base_url=args.base_url,
        timeout=DEFAULT_TIMEOUT,
    )

    print("[分析] 正在提取角色信息 ...")
    character_data = build_character_data(
        client=client,
        model=args.text_model,
        novel_text=novel_text,
    )

    synopsis_path = save_script_synopsis(
        output_dir=output_dir,
        movie_script_raw=novel_text,
        character_names=character_data["Character"],
    )
    profiles_path = save_character_profiles(output_dir, character_data["CharacterProfiles"])

    print(f"[保存] 已写入: {synopsis_path}")
    print(f"[保存] 已写入: {profiles_path}")

    print("[生成] 正在生成角色图片...")
    generate_character_images(
        client=client,
        image_model=args.image_model,
        output_dir=output_dir,
        profiles=character_data["CharacterProfiles"],
    )

    print("\n全部完成。输出目录：")
    print(output_dir)
    print("\n生成结果：")
    print(f"- {output_dir / 'script_synopsis.json'}")
    print(f"- {output_dir / 'character_profiles.json'}")
    print(f"- {output_dir / 'character_list'}")


if __name__ == "__main__":
    main()
