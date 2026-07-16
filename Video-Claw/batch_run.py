#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
批量调用 AIGC-Claw / Video-Claw 的 core workflow，把文件夹里的小说逐个生成视频。

它走的是网页端同款接口：
1. POST /api/project/start
2. POST /api/project/{session_id}/execute/{stage}
3. GET  /api/project/{session_id}/status
4. GET  /api/project/{session_id}/artifact/{stage}

运行前提：
1. 先启动后端：
   cd /home/dancer/pro/novel2film/AIGC-Claw/video-claw/video-claw/backend
   python api_server.py

2. 确认 ffmpeg / edge-tts 等依赖正常。
3. 建议确认 backend/code 已经移动到大容量磁盘，避免 No space left on device。

运行示例：
   cd /home/dancer/pro/novel2film/AIGC-Claw/video-claw/video-claw

   python batch_run_core_novels.py \
     --input-dir /home/dancer/pro/novels \
     --style "2D animated film style, consistent character design, cinematic lighting" \
     --episodes 1 \
     --ratio 16:9 \
     --resolution 1080P \
     --video-duration 5 \
     --mapping-json batch_core_outputs.json \
     --skip-done
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any
import re

import requests


DEFAULT_BACKEND = "http://127.0.0.1:8000"

# 如果 /api/stages 获取失败，就使用这个兜底顺序。
# 如果你项目实际 stage 名不一样，可以用 --stages 手动指定。
FALLBACK_STAGES = [
    "script_generation",
    "character_generation",
    "storyboard_generation",
    "reference_generation",
    "video_generation",
    "editing",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch run AIGC-Claw core workflow for all novels in a folder."
    )

    parser.add_argument("--input-dir", required=True, help="小说文件夹路径")
    parser.add_argument("--backend", default=DEFAULT_BACKEND, help="后端地址")
    parser.add_argument("--patterns", default="*.txt,*.md", help="要处理的文件模式，逗号分隔，例如 *.txt,*.md")
    parser.add_argument("--recursive", action="store_true", help="是否递归读取子文件夹")
    parser.add_argument("--max-files", type=int, default=0, help="最多处理多少个文件，0 表示不限制")

    parser.add_argument(
        "--style",
        default="2D animated film style, consistent character design, cinematic lighting",
        help="统一视频/图像风格",
    )
    parser.add_argument("--episodes", type=int, default=1, help="生成集数，通常设为 1")
    parser.add_argument("--ratio", default="16:9", help="视频比例，例如 16:9 / 9:16 / 1:1")
    parser.add_argument("--resolution", default="1080P", help="图像/视频分辨率，例如 720P / 1080P")
    parser.add_argument("--video-duration", type=int, default=5, help="每个视频片段时长，Wan2.7 建议 5 或 10")

    parser.add_argument(
        "--stages",
        default="",
        help="手动指定 stage 顺序，逗号分隔；为空则自动读取 /api/stages",
    )
    parser.add_argument("--skip-editing", action="store_true", help="跳过 editing 阶段")
    parser.add_argument("--sleep-between", type=int, default=5, help="每个小说任务之间暂停几秒")

    parser.add_argument("--manifest", default="batch_core_manifest.jsonl", help="JSONL 运行记录文件")
    parser.add_argument("--failed-list", default="batch_core_failed.txt", help="失败文件列表")
    parser.add_argument(
        "--mapping-json",
        default="batch_core_outputs.json",
        help="全局映射 JSON：记录每个生成 session / 文件夹对应哪篇小说",
    )

    parser.add_argument("--skip-done", action="store_true", help="如果 mapping-json 里已有 completed 记录，则跳过")
    parser.add_argument(
        "--save-novel-text-in-json",
        action="store_true",
        help="是否把小说全文也写入 mapping JSON 和 source_info.json；默认只保存路径、摘要和 hash",
    )

    parser.add_argument("--min-chars", type=int, default=1, help="小说最少字符数，小于该值跳过")
    parser.add_argument("--max-chars", type=int, default=0, help="小说最大字符数，0 表示不限制")

    parser.add_argument(
    "--language",
    default="auto",
    choices=["auto", "English", "Chinese"],
    help="输出语言。auto 表示根据小说内容自动判断。",
    )

    parser.add_argument(
        "--english-voice",
        default="en-US-JennyNeural",
        help="英文小说使用的 Edge TTS voice",
    )

    parser.add_argument(
        "--chinese-voice",
        default="zh-CN-YunjianNeural",
        help="中文小说使用的 Edge TTS voice",
    )

    return parser.parse_args()


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def safe_print(msg: str) -> None:
    print(msg, flush=True)


def request_json(method: str, url: str, **kwargs) -> Any:
    resp = requests.request(method, url, timeout=60, **kwargs)
    if not resp.ok:
        safe_print(f"\n[HTTP ERROR] {method} {url}")
        safe_print(str(resp.status_code))
        safe_print(resp.text[:3000])
        resp.raise_for_status()

    if not resp.text.strip():
        return {}

    return resp.json()


def normalize_stage_item(item: Any) -> str | None:
    if isinstance(item, str):
        return item.strip() or None

    if isinstance(item, dict):
        for key in ("id", "value", "name", "stage", "key"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

    return None


def get_stages(base_url: str, manual_stages: str = "", skip_editing: bool = False) -> list[str]:
    if manual_stages.strip():
        stages = [s.strip() for s in manual_stages.split(",") if s.strip()]
    else:
        try:
            data = request_json("GET", f"{base_url}/api/stages")

            raw_stages = None
            if isinstance(data, list):
                raw_stages = data
            elif isinstance(data, dict):
                raw_stages = (
                    data.get("stages")
                    or data.get("data")
                    or data.get("items")
                    or data.get("workflow")
                )

            stages = []
            if isinstance(raw_stages, list):
                for item in raw_stages:
                    stage = normalize_stage_item(item)
                    if stage:
                        stages.append(stage)

            if not stages:
                safe_print("[warn] /api/stages 没有解析出 stage，使用兜底顺序。")
                stages = FALLBACK_STAGES[:]

        except Exception as exc:
            safe_print(f"[warn] 获取 /api/stages 失败，使用兜底顺序：{exc}")
            stages = FALLBACK_STAGES[:]

    if skip_editing:
        stages = [s for s in stages if s != "editing"]

    return stages


def discover_novel_files(input_dir: Path, patterns: str, recursive: bool) -> list[Path]:
    result: list[Path] = []
    seen: set[Path] = set()

    for pat in [p.strip() for p in patterns.split(",") if p.strip()]:
        iterator = input_dir.rglob(pat) if recursive else input_dir.glob(pat)
        for path in iterator:
            if not path.is_file():
                continue

            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                result.append(resolved)

    result.sort(key=lambda p: str(p))
    return result


def read_text_file(path: Path) -> str:
    # 优先 UTF-8；中文 txt 常见的 GBK/GB18030 也兜底支持。
    for enc in ("utf-8", "utf-8-sig", "gbk", "gb18030"):
        try:
            return path.read_text(encoding=enc).strip()
        except UnicodeDecodeError:
            continue

    raise UnicodeDecodeError("unknown", b"", 0, 1, f"无法识别文本编码：{path}")

def detect_language(text: str) -> str:
    """
    粗略检测小说主语言。
    返回：
    - "English"
    - "Chinese"
    """
    chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    english_letters = len(re.findall(r"[A-Za-z]", text))

    # 英文字母远多于中文字符，就认为是英文小说
    if english_letters > max(50, chinese_chars * 2):
        return "English"

    return "Chinese"


def language_config(target_language: str) -> dict[str, str]:
    if target_language.lower().startswith("english"):
        return {
            "target_language": "English",
            "dialogue_language": "English",
            "narration_language": "English",
            "subtitle_language": "English",
            "prompt_language": "English",
            "tts_voice": "en-US-JennyNeural",
            "language_instruction": (
                "The source novel is in English. "
                "All generated screenplay, character dialogue, narration, storyboard text, "
                "subtitles, on-screen text, image prompts, and video prompts must be in English. "
                "Do not translate the story into Chinese. "
                "Preserve original English names, dialogue style, relationships, events, and tone. "
                "If the source contains direct dialogue, keep its meaning and write the dialogue in natural English."
            ),
        }

    return {
        "target_language": "Chinese",
        "dialogue_language": "Chinese",
        "narration_language": "Chinese",
        "subtitle_language": "Chinese",
        "prompt_language": "Chinese",
        "tts_voice": "zh-CN-YunjianNeural",
        "language_instruction": (
            "The source novel is in Chinese. "
            "All generated screenplay, character dialogue, narration, storyboard text, "
            "subtitles, on-screen text, image prompts, and video prompts must be in Chinese. "
            "Do not translate the story into English."
        ),
    }

def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def append_failed(path: Path, novel_path: Path, error: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(f"{novel_path}\t{error}\n")


def load_done_from_mapping(mapping_path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}

    if not mapping_path.exists():
        return done

    try:
        data = json.loads(mapping_path.read_text(encoding="utf-8"))
    except Exception:
        return done

    items = data.get("items", []) if isinstance(data, dict) else []
    if not isinstance(items, list):
        return done

    for item in items:
        if not isinstance(item, dict):
            continue

        status = item.get("status")
        novel = item.get("novel") or {}
        source_path = novel.get("source_path")

        if status == "completed" and source_path:
            done[str(Path(source_path).resolve())] = item

    return done


def start_project(base_url: str, payload: dict[str, Any]) -> str:
    data = request_json("POST", f"{base_url}/api/project/start", json=payload)

    session_id = data.get("session_id") or data.get("id")
    if not session_id:
        raise RuntimeError(f"启动项目失败，返回中没有 session_id：{data}")

    return str(session_id)


def parse_stream_line(line: str) -> dict[str, Any] | None:
    line = line.strip()
    if not line:
        return None

    # 兼容 SSE: data: {...}
    if line.startswith("data:"):
        line = line[len("data:"):].strip()

    if line in {"[DONE]", "DONE"}:
        return {"type": "done"}

    try:
        return json.loads(line)
    except Exception:
        return {"type": "raw", "content": line}


def print_event(stage: str, event: dict[str, Any]) -> None:
    event_type = event.get("type") or event.get("event") or event.get("status")
    phase = event.get("phase")
    step = event.get("step")
    percent = event.get("percent") or event.get("progress")
    content = event.get("content") or event.get("message") or event.get("error")

    parts = [f"[{stage}]"]

    if event_type:
        parts.append(str(event_type))
    if phase:
        parts.append(f"phase={phase}")
    if step:
        parts.append(f"step={step}")
    if percent is not None:
        parts.append(f"progress={percent}")
    if content:
        text = str(content).replace("\n", " ")
        if len(text) > 300:
            text = text[:300] + "..."
        parts.append(text)

    safe_print(" | ".join(parts))


def execute_stage(base_url: str, session_id: str, stage: str, payload: dict[str, Any]) -> None:
    url = f"{base_url}/api/project/{session_id}/execute/{stage}"

    safe_print(f"\n========== EXECUTE {stage} ==========")

    with requests.post(url, json=payload, stream=True, timeout=None) as resp:
        if not resp.ok:
            safe_print(resp.text[:3000])
            resp.raise_for_status()

        got_any_event = False

        for raw_line in resp.iter_lines(decode_unicode=True):
            if raw_line is None:
                continue

            event = parse_stream_line(raw_line)
            if event is None:
                continue

            got_any_event = True

            if event.get("type") == "done":
                break

            print_event(stage, event)

            event_type = str(event.get("type") or event.get("event") or event.get("status") or "").lower()
            content = event.get("content") or event.get("message") or event.get("error") or ""

            if event_type in {"error", "failed", "failure"} or "error" in event_type:
                raise RuntimeError(f"stage={stage} failed: {content}")

        if not got_any_event:
            safe_print(f"[warn] stage={stage} 没有返回流式事件，可能后端实现是一次性返回。")

    safe_print(f"========== DONE {stage} ==========\n")


def get_status(base_url: str, session_id: str) -> dict[str, Any]:
    try:
        return request_json("GET", f"{base_url}/api/project/{session_id}/status")
    except Exception as exc:
        return {"status_error": str(exc)}


def get_artifact(base_url: str, session_id: str, stage: str) -> dict[str, Any]:
    try:
        return request_json("GET", f"{base_url}/api/project/{session_id}/artifact/{stage}")
    except Exception as exc:
        return {"artifact_error": str(exc)}


def build_payload(
    novel_text: str,
    novel_path: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    title = novel_path.stem
    if args.language == "auto":
        target_language = detect_language(novel_text)
    else:
        target_language = args.language

    lang_cfg = language_config(target_language)

    if target_language == "English":
        lang_cfg["tts_voice"] = args.english_voice
    else:
        lang_cfg["tts_voice"] = args.chinese_voice
    # 多写一些同义字段，是为了兼容 core agent 里不同阶段的取值方式。
    return {
        "title": title,
        "name": title,

        "idea": novel_text,
        "text": novel_text,
        "story": novel_text,
        "source_text": novel_text,
        "prompt": novel_text,

        "style": (
            args.style
            + "\n"
            + lang_cfg["language_instruction"]
        ),
        "story_style": (
            args.style
            + "\n"
            + lang_cfg["language_instruction"]
        ),
        "style_control": (
            args.style
            + "\n"
            + lang_cfg["language_instruction"]
        ),

        "episodes": args.episodes,
        "episode_count": args.episodes,
        "num_episodes": args.episodes,

        "video_ratio": args.ratio,
        "ratio": args.ratio,

        "image_resolution": args.resolution,
        "resolution": args.resolution,

        "video_duration": args.video_duration,
        "duration": args.video_duration,

        "llm_model": "gemini-3.1-pro-preview",
        "vlm_model": "gemini-3.1-pro-preview",
        "eval_model": "gemini-3.1-pro-preview",
        "image_model": "gemini-3.1-flash-image-preview",
        "image_t2i_model": "gemini-3.1-flash-image-preview",
        "image_it2i_model": "gemini-3.1-flash-image-preview",
        "video_model": "wan2.7-r2v",

        "models": {
            "llm": "gemini-3.1-pro-preview",
            "vlm": "gemini-3.1-pro-preview",
            "eval": "gemini-3.1-pro-preview",
            "image_t2i": "gemini-3.1-flash-image-preview",
            "image_it2i": "gemini-3.1-flash-image-preview",
            "video": "wan2.7-r2v",
        },

        # 给 agent 一个明确倾向：尽量还原原文，不要自由发挥。
        "faithful_mode": True,
        "rewrite_mode": "faithful",
        "adaptation_mode": "faithful",
        "require_source_fidelity": True,

        "source_file": str(novel_path.resolve()),

        "target_language": lang_cfg["target_language"],
        "output_language": lang_cfg["target_language"],
        "dialogue_language": lang_cfg["dialogue_language"],
        "narration_language": lang_cfg["narration_language"],
        "subtitle_language": lang_cfg["subtitle_language"],
        "prompt_language": lang_cfg["prompt_language"],
        "language_instruction": lang_cfg["language_instruction"],

        "tts_voice": lang_cfg["tts_voice"],
    }


def project_root() -> Path:
    # 脚本建议放在 video-claw/video-claw 根目录。
    return Path(__file__).resolve().parent


def guess_output_paths(session_id: str) -> dict[str, str]:
    root = project_root()
    backend_dir = root / "backend"

    return {
        "session_json": str(backend_dir / "code" / "data" / "sessions" / f"{session_id}.json"),
        "script_result": str(backend_dir / "code" / "result" / "script" / f"{session_id}.json"),
        "image_dir": str(backend_dir / "code" / "result" / "image" / session_id),
        "video_dir": str(backend_dir / "code" / "result" / "video" / session_id),
    }


def find_mp4_files(video_dir: str) -> list[str]:
    path = Path(video_dir)
    if not path.exists():
        return []
    return [str(p.resolve()) for p in sorted(path.rglob("*.mp4"))]


def build_source_mapping_record(
    novel_path: Path,
    novel_text: str,
    session_id: str,
    status: str,
    output_paths: dict[str, str],
    args: argparse.Namespace,
    elapsed_seconds: float,
    error: str | None = None,
) -> dict[str, Any]:
    novel_info: dict[str, Any] = {
        "source_path": str(novel_path.resolve()),
        "source_name": novel_path.name,
        "source_stem": novel_path.stem,
        "chars": len(novel_text),
        "sha256": sha256_text(novel_text),
        "preview": novel_text[:500],
    }

    if getattr(args, "save_novel_text_in_json", False):
        novel_info["text"] = novel_text

    record: dict[str, Any] = {
        "updated_at": now_str(),
        "status": status,
        "session_id": session_id,
        "novel": novel_info,
        "generation": {
            "episodes": args.episodes,
            "style": args.style,
            "ratio": args.ratio,
            "resolution": args.resolution,
            "video_duration": args.video_duration,
            "elapsed_seconds": round(elapsed_seconds, 2),
        },
        "paths": output_paths,
        "mp4_files": find_mp4_files(output_paths.get("video_dir", "")),
    }

    if error:
        record["error"] = error

    return record


def update_mapping_json(mapping_path: Path, record: dict[str, Any]) -> None:
    """
    写全局 JSON 映射表：
    {
      "updated_at": "...",
      "count": 2,
      "items": [
        {
          "session_id": "...",
          "novel": {...},
          "paths": {...}
        }
      ]
    }
    """
    mapping_path.parent.mkdir(parents=True, exist_ok=True)

    if mapping_path.exists():
        try:
            data = json.loads(mapping_path.read_text(encoding="utf-8"))
        except Exception:
            data = {"items": []}
    else:
        data = {"items": []}

    if not isinstance(data, dict):
        data = {"items": []}

    items = data.get("items")
    if not isinstance(items, list):
        items = []

    session_id = record.get("session_id")
    source_path = record.get("novel", {}).get("source_path")

    replaced = False
    for i, item in enumerate(items):
        same_session = session_id and item.get("session_id") == session_id
        same_source = source_path and item.get("novel", {}).get("source_path") == source_path

        if same_session or same_source:
            items[i] = record
            replaced = True
            break

    if not replaced:
        items.append(record)

    data["updated_at"] = now_str()
    data["count"] = len(items)
    data["items"] = items

    tmp_path = mapping_path.with_suffix(mapping_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(mapping_path)


def write_source_info_files(record: dict[str, Any]) -> None:
    """
    在每个生成文件夹里写 source_info.json。
    主要写到：
    - code/result/image/<session_id>/source_info.json
    - code/result/video/<session_id>/source_info.json
    - code/result/script/source_info_<session_id>.json
    """
    paths = record.get("paths") or {}

    for key in ("image_dir", "video_dir"):
        folder = paths.get(key)
        if not folder:
            continue

        folder_path = Path(folder)
        folder_path.mkdir(parents=True, exist_ok=True)

        info_path = folder_path / "source_info.json"
        info_path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    script_result = paths.get("script_result")
    if script_result:
        script_path = Path(script_result)
        script_path.parent.mkdir(parents=True, exist_ok=True)
        info_path = script_path.parent / f"source_info_{record.get('session_id')}.json"
        info_path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def run_one_file(
    novel_path: Path,
    index: int,
    total: int,
    args: argparse.Namespace,
    stages: list[str],
    manifest_path: Path,
    failed_path: Path,
    mapping_path: Path,
) -> None:
    base_url = args.backend.rstrip("/")

    safe_print("\n" + "=" * 100)
    safe_print(f"[{index}/{total}] START: {novel_path}")
    safe_print("=" * 100)

    novel_text = read_text_file(novel_path)
    char_count = len(novel_text)

    if char_count < args.min_chars:
        safe_print(f"[skip] 字符数太少：{char_count} < {args.min_chars}")
        return

    if args.max_chars > 0 and char_count > args.max_chars:
        safe_print(f"[skip] 字符数太多：{char_count} > {args.max_chars}")
        return

    payload = build_payload(novel_text, novel_path, args)

    start_time = time.time()
    session_id = ""

    try:
        session_id = start_project(base_url, payload)
        safe_print(f"[created] session_id={session_id}")

        stage_payload = dict(payload)
        stage_payload["session_id"] = session_id

        for stage in stages:
            execute_stage(base_url, session_id, stage, stage_payload)

        status = get_status(base_url, session_id)
        video_artifact = get_artifact(base_url, session_id, "video_generation")
        output_paths = guess_output_paths(session_id)

        # JSONL 运行记录
        manifest_record = {
            "time": now_str(),
            "status": "completed",
            "source_path": str(novel_path.resolve()),
            "source_name": novel_path.name,
            "chars": char_count,
            "session_id": session_id,
            "elapsed_seconds": round(time.time() - start_time, 2),
            "status_response": status,
            "video_artifact": video_artifact,
            "paths": output_paths,
        }
        append_jsonl(manifest_path, manifest_record)

        # 全局 JSON 映射 + 每个输出目录 source_info.json
        mapping_record = build_source_mapping_record(
            novel_path=novel_path,
            novel_text=novel_text,
            session_id=session_id,
            status="completed",
            output_paths=output_paths,
            args=args,
            elapsed_seconds=time.time() - start_time,
        )
        mapping_record["status_response"] = status
        mapping_record["video_artifact"] = video_artifact

        update_mapping_json(mapping_path, mapping_record)
        write_source_info_files(mapping_record)

        safe_print(f"[completed] {novel_path.name}")
        safe_print(json.dumps(output_paths, ensure_ascii=False, indent=2))

    except KeyboardInterrupt:
        raise

    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        tb = traceback.format_exc()

        safe_print(f"[failed] {novel_path.name}: {err}")
        safe_print(tb)

        output_paths = guess_output_paths(session_id) if session_id else {}

        manifest_record = {
            "time": now_str(),
            "status": "failed",
            "source_path": str(novel_path.resolve()),
            "source_name": novel_path.name,
            "chars": char_count,
            "session_id": session_id,
            "elapsed_seconds": round(time.time() - start_time, 2),
            "error": err,
            "traceback": tb,
            "paths": output_paths,
        }
        append_jsonl(manifest_path, manifest_record)
        append_failed(failed_path, novel_path, err)

        if session_id:
            mapping_record = build_source_mapping_record(
                novel_path=novel_path,
                novel_text=novel_text,
                session_id=session_id,
                status="failed",
                output_paths=output_paths,
                args=args,
                elapsed_seconds=time.time() - start_time,
                error=err,
            )
            mapping_record["traceback"] = tb

            update_mapping_json(mapping_path, mapping_record)
            write_source_info_files(mapping_record)


def main() -> None:
    args = parse_args()

    input_dir = Path(args.input_dir).expanduser().resolve()
    if not input_dir.exists():
        raise FileNotFoundError(f"输入文件夹不存在：{input_dir}")

    manifest_path = Path(args.manifest).expanduser().resolve()
    failed_path = Path(args.failed_list).expanduser().resolve()
    mapping_path = Path(args.mapping_json).expanduser().resolve()

    files = discover_novel_files(input_dir, args.patterns, args.recursive)

    if args.max_files > 0:
        files = files[: args.max_files]

    if args.skip_done:
        done = load_done_from_mapping(mapping_path)
        files = [p for p in files if str(p.resolve()) not in done]

    stages = get_stages(args.backend.rstrip("/"), args.stages, args.skip_editing)

    safe_print("========== BATCH CONFIG ==========")
    safe_print(f"input_dir    : {input_dir}")
    safe_print(f"file_count   : {len(files)}")
    safe_print(f"backend      : {args.backend}")
    safe_print(f"episodes     : {args.episodes}")
    safe_print(f"ratio        : {args.ratio}")
    safe_print(f"resolution   : {args.resolution}")
    safe_print(f"duration     : {args.video_duration}")
    safe_print(f"style        : {args.style}")
    safe_print(f"manifest     : {manifest_path}")
    safe_print(f"failed_list  : {failed_path}")
    safe_print(f"mapping_json : {mapping_path}")
    safe_print(f"recursive    : {args.recursive}")
    safe_print(f"patterns     : {args.patterns}")
    safe_print("stages:")
    for s in stages:
        safe_print(f"  - {s}")
    safe_print("==================================")

    if not files:
        safe_print("[done] 没有需要处理的小说文件。")
        return

    for idx, novel_path in enumerate(files, 1):
        run_one_file(
            novel_path=novel_path,
            index=idx,
            total=len(files),
            args=args,
            stages=stages,
            manifest_path=manifest_path,
            failed_path=failed_path,
            mapping_path=mapping_path,
        )

        if idx < len(files) and args.sleep_between > 0:
            safe_print(f"[sleep] {args.sleep_between}s")
            time.sleep(args.sleep_between)

    safe_print("\n========== ALL DONE ==========")
    safe_print(f"manifest    : {manifest_path}")
    safe_print(f"failed_list : {failed_path}")
    safe_print(f"mapping_json: {mapping_path}")
    safe_print("==============================\n")


if __name__ == "__main__":
    main()