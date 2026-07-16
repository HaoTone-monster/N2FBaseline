#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
直接调用 AIGC-Claw / Video-Claw 的 core workflow 流程。

它走的是网页端同款接口：
1. POST /api/project/start
2. POST /api/project/{session_id}/execute/{stage}
3. GET  /api/project/{session_id}/status
4. GET  /api/project/{session_id}/artifact/{stage}

运行前先启动后端：
    cd backend
    python api_server.py

运行示例：
    python run_core_novel_to_movie.py \
      --novel ./my_novel.txt \
      --style "2D animated film style, consistent character design" \
      --episodes 1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import requests


DEFAULT_BACKEND = "http://127.0.0.1:8000"

# 如果 /api/stages 获取失败，就用这个兜底顺序。
# 如果你实际 /api/stages 返回不同 stage 名，脚本会优先使用接口返回值。
FALLBACK_STAGES = [
    "script_generation",
    "character_generation",
    "storyboard_generation",
    "reference_generation",
    "video_generation",
    "editing",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--novel", required=True, help="小说/剧本文本路径")
    parser.add_argument("--backend", default=DEFAULT_BACKEND, help="后端地址")
    parser.add_argument("--style", default="2D animated film style, consistent character design, cinematic lighting")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--ratio", default="16:9")
    parser.add_argument("--resolution", default="1080P")
    parser.add_argument("--video-duration", type=int, default=5)
    parser.add_argument(
        "--stages",
        default="",
        help="手动指定 stage 顺序，逗号分隔。为空时自动读取 /api/stages。",
    )
    parser.add_argument("--skip-editing", action="store_true", help="跳过 editing 阶段")
    return parser.parse_args()


def request_json(method: str, url: str, **kwargs) -> Any:
    resp = requests.request(method, url, timeout=60, **kwargs)
    if not resp.ok:
        print(f"\n[HTTP ERROR] {method} {url}")
        print(resp.status_code)
        print(resp.text[:2000])
        resp.raise_for_status()
    if not resp.text.strip():
        return {}
    return resp.json()


def normalize_stage_item(item: Any) -> str | None:
    if isinstance(item, str):
        return item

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
                print("[warn] /api/stages 没有解析出 stage，使用兜底顺序。")
                stages = FALLBACK_STAGES[:]

        except Exception as exc:
            print(f"[warn] 获取 /api/stages 失败，使用兜底顺序：{exc}")
            stages = FALLBACK_STAGES[:]

    if skip_editing:
        stages = [s for s in stages if s != "editing"]

    return stages


def start_project(base_url: str, payload: dict[str, Any]) -> str:
    print("\n========== START PROJECT ==========")
    data = request_json("POST", f"{base_url}/api/project/start", json=payload)

    session_id = data.get("session_id") or data.get("id")
    if not session_id:
        raise RuntimeError(f"启动项目失败，返回中没有 session_id：{data}")

    print(f"session_id: {session_id}")
    print("===================================\n")
    return session_id


def print_event(event: dict[str, Any]) -> None:
    event_type = event.get("type") or event.get("event") or event.get("status")
    phase = event.get("phase")
    step = event.get("step")
    percent = event.get("percent") or event.get("progress")
    content = event.get("content") or event.get("message")

    parts = []
    if event_type:
        parts.append(str(event_type))
    if phase:
        parts.append(f"phase={phase}")
    if step:
        parts.append(f"step={step}")
    if percent is not None:
        parts.append(f"progress={percent}")
    if content:
        parts.append(str(content))

    if parts:
        print("[event] " + " | ".join(parts), flush=True)
    else:
        print("[event] " + json.dumps(event, ensure_ascii=False), flush=True)


def execute_stage(base_url: str, session_id: str, stage: str, payload: dict[str, Any]) -> None:
    url = f"{base_url}/api/project/{session_id}/execute/{stage}"

    print(f"\n========== EXECUTE STAGE: {stage} ==========")

    # 这里使用 stream=True，因为网页端 runStage 也是处理流式事件。
    with requests.post(url, json=payload, stream=True, timeout=None) as resp:
        if not resp.ok:
            print(resp.status_code)
            print(resp.text[:3000])
            resp.raise_for_status()

        got_any_line = False

        for raw_line in resp.iter_lines(decode_unicode=True):
            if raw_line is None:
                continue

            line = raw_line.strip()
            if not line:
                continue

            got_any_line = True

            # 兼容 SSE:
            # data: {...}
            if line.startswith("data:"):
                line = line[len("data:"):].strip()

            if line in {"[DONE]", "DONE"}:
                break

            try:
                event = json.loads(line)
            except Exception:
                print(f"[raw] {line}", flush=True)
                continue

            print_event(event)

            event_type = str(event.get("type") or event.get("event") or event.get("status") or "").lower()
            content = event.get("content") or event.get("message") or event.get("error") or ""

            if event_type in {"error", "failed", "failure"}:
                raise RuntimeError(f"stage={stage} failed: {content}")

            # 有些后端事件可能是 {"type":"stage_error","content":"..."}
            if "error" in event_type:
                raise RuntimeError(f"stage={stage} error: {content}")

        if not got_any_line:
            # 有些接口可能不是流式，而是一次性 JSON，这里不一定是错。
            print("[warn] stage 没有返回流式事件，可能是后端直接完成或接口实现不同。")

    print(f"========== STAGE DONE: {stage} ==========\n")


def get_status(base_url: str, session_id: str) -> dict[str, Any]:
    try:
        return request_json("GET", f"{base_url}/api/project/{session_id}/status")
    except Exception as exc:
        print(f"[warn] 获取 status 失败：{exc}")
        return {}


def get_artifact(base_url: str, session_id: str, stage: str) -> dict[str, Any]:
    try:
        return request_json("GET", f"{base_url}/api/project/{session_id}/artifact/{stage}")
    except Exception as exc:
        print(f"[warn] 获取 artifact/{stage} 失败：{exc}")
        return {}


def main() -> None:
    args = parse_args()
    base_url = args.backend.rstrip("/")

    novel_path = Path(args.novel).expanduser().resolve()
    if not novel_path.exists():
        raise FileNotFoundError(f"小说文件不存在：{novel_path}")

    novel_text = novel_path.read_text(encoding="utf-8").strip()
    if not novel_text:
        raise ValueError("小说文本为空。")

    # 多写一些同义字段，是为了兼容不同 agent / 前端版本的字段名。
    # 不同 stage 需要什么字段，它自己会从 input_data / state.meta 里取。
    payload = {
        "idea": novel_text,
        "text": novel_text,
        "story": novel_text,
        "source_text": novel_text,
        "prompt": novel_text,

        "style": args.style,
        "story_style": args.style,
        "style_control": args.style,

        "episodes": args.episodes,
        "episode_count": args.episodes,
        "num_episodes": args.episodes,

        "video_ratio": args.ratio,
        "ratio": args.ratio,
        "image_resolution": args.resolution,
        "resolution": args.resolution,
        "video_duration": args.video_duration,
        "duration": args.video_duration,

        # 你的模型配置
        "llm_model": "gemini-3.1-pro-preview",
        "vlm_model": "gemini-3.1-pro-preview",
        "eval_model": "gemini-3.1-pro-preview",
        "image_model": "gemini-3.1-flash-image-preview",
        "image_t2i_model": "gemini-3.1-flash-image-preview",
        "image_it2i_model": "gemini-3.1-flash-image-preview",
        "video_model": "wan2.7-r2v",

        # 有些代码会从 models 字段取
        "models": {
            "llm": "gemini-3.1-pro-preview",
            "vlm": "gemini-3.1-pro-preview",
            "eval": "gemini-3.1-pro-preview",
            "image_t2i": "gemini-3.1-flash-image-preview",
            "image_it2i": "gemini-3.1-flash-image-preview",
            "video": "wan2.7-r2v",
        },

        # 额外约束：让它更像小说还原，而不是自由扩写
        "faithful_mode": True,
        "rewrite_mode": "faithful",
        "adaptation_mode": "faithful",
        "require_source_fidelity": True,
    }

    print("========== PAYLOAD SUMMARY ==========")
    print(f"novel_path: {novel_path}")
    print(f"text_chars: {len(novel_text)}")
    print(f"episodes  : {args.episodes}")
    print(f"style     : {args.style}")
    print(f"backend   : {base_url}")
    print("=====================================\n")

    session_id = start_project(base_url, payload)

    stages = get_stages(base_url, manual_stages=args.stages, skip_editing=args.skip_editing)
    print("========== STAGES ==========")
    for s in stages:
        print(f"- {s}")
    print("============================\n")

    for stage in stages:
        # 每个 stage 都传同一套 payload，同时补 session_id。
        stage_payload = dict(payload)
        stage_payload["session_id"] = session_id

        execute_stage(base_url, session_id, stage, stage_payload)

        status = get_status(base_url, session_id)
        if status:
            print("[status]")
            print(json.dumps(status, ensure_ascii=False, indent=2)[:3000])

    print("\n========== FINAL STATUS ==========")
    final_status = get_status(base_url, session_id)
    print(json.dumps(final_status, ensure_ascii=False, indent=2))

    print("\n========== VIDEO ARTIFACT ==========")
    video_artifact = get_artifact(base_url, session_id, "video_generation")
    print(json.dumps(video_artifact, ensure_ascii=False, indent=2)[:5000])

    print("\n========== POSSIBLE OUTPUT DIRS ==========")
    backend_dir = Path(__file__).resolve().parent / "backend"
    print(f"session json : {backend_dir / 'code' / 'data' / 'sessions' / f'{session_id}.json'}")
    print(f"script result: {backend_dir / 'code' / 'result' / 'script' / f'{session_id}.json'}")
    print(f"image dir    : {backend_dir / 'code' / 'result' / 'image' / session_id}")
    print(f"video dir    : {backend_dir / 'code' / 'result' / 'video' / session_id}")
    print("========================================\n")


if __name__ == "__main__":
    main()