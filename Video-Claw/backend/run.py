#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
不启动前端/后端服务，直接调用 backend pipeline 生成电影。

运行位置：
    cd /home/dancer/pro/novel2film/AIGC-Claw/video-claw/video-claw/backend

运行示例：
    python run_novel_to_movie_direct.py --novel ../my_novel.txt --title "我的小说电影"
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from pipelines.runner import run_pipeline_task
from pipelines.storage import create_task, load_task


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--novel", required=True, help="小说/剧本文本路径")
    parser.add_argument("--title", default="", help="标题")
    parser.add_argument("--ratio", default="16:9", help="视频比例")
    parser.add_argument("--duration", type=int, default=5, help="每个视频片段时长，建议 5 或 10")
    parser.add_argument("--subtitles", action="store_true", help="是否开启字幕")
    return parser.parse_args()


async def main_async():
    args = parse_args()

    novel_path = Path(args.novel).expanduser().resolve()
    if not novel_path.exists():
        raise FileNotFoundError(f"小说文件不存在：{novel_path}")

    novel_text = novel_path.read_text(encoding="utf-8").strip()
    if not novel_text:
        raise ValueError("小说文本为空。")

    params = {
        "text": novel_text,
        "mode": "copy",
        "title": args.title or novel_path.stem,

        "llm_model": "gemini-3.1-pro-preview",
        "image_model": "gemini-3.1-flash-image-preview",
        "video_model": "wan2.7-r2v",

        "video_mode": "dynamic_video",
        "generate_videos": True,

        "video_ratio": args.ratio,
        "image_resolution": "1080P",
        "video_duration": args.duration,

        "enable_subtitles": bool(args.subtitles),
        "subtitle_render_mode": "postprocess",

        "tts_voice": "zh-CN-YunjianNeural",
        "tts_speed": 1.2,

        "style_control": (
            "2D animated film style, consistent character design, "
            "cinematic composition, soft lighting, detailed backgrounds, "
            "stable visual style across all shots, no live-action look, no photorealism."
        ),

        "negative_prompt": (
            "low quality, blurry, distorted face, bad anatomy, extra limbs, "
            "flickering, unstable background, inconsistent character design, watermark, text artifacts"
        ),
    }

    metadata = create_task(pipeline="standard", input_params=params)
    task_id = metadata["task_id"]

    print("========== TASK CREATED ==========")
    print(f"task_id    : {task_id}")
    print(f"output_dir : {metadata['output_dir']}")
    print("==================================")

    await run_pipeline_task(task_id, "standard", params)

    final_metadata = load_task(task_id)
    if not final_metadata:
        raise RuntimeError(f"Task metadata not found: {task_id}")

    print("\n========== TASK RESULT ==========")
    print(f"status     : {final_metadata.get('status')}")
    print(f"output_dir : {final_metadata.get('output_dir')}")

    if final_metadata.get("status") == "failed":
        print(final_metadata.get("error"))
        raise RuntimeError("Pipeline failed.")

    output = final_metadata.get("output") or {}
    print(f"final_video: {output.get('final_video')}")
    print("=================================\n")


def main():
    asyncio.run(main_async())


if __name__ == "__main__":
    main()