#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
合并一个结果目录里的所有 shot_*.mp4，并重编码成跨 Windows/macOS/Linux 更兼容的 MP4。

默认输出：
- MP4
- H.264 / libx264
- yuv420p
- AAC 48kHz
- 24fps
- 1920x1080
- faststart

典型用法：
python merge_shots_compatible.py \
  --result_dir /home/dancer/pro/novel2film/VideoGen-of-Thought/story_outputs/test3/测试/seed3407/测试 \
  --output_name final_video.mp4 \
  --overwrite
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence


def quote_arg(x: str) -> str:
    x = str(x)
    if re.search(r"\s|['\"()]", x):
        return '"' + x.replace('"', '\\"') + '"'
    return x


def run_cmd(cmd: Sequence[str], verbose: bool = True):
    if verbose:
        print("[CMD]", " ".join(quote_arg(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True)


def check_tool(name: str):
    if shutil.which(name) is None:
        raise RuntimeError(f"找不到 {name}，请先安装 ffmpeg/ffprobe，并确保在 PATH 中。")


def natural_key(path: Path):
    parts = re.split(r"(\d+)", str(path))
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def find_shots(result_dir: Path, shot_glob: Optional[str]) -> List[Path]:
    if shot_glob:
        shots = sorted(result_dir.glob(shot_glob), key=natural_key)
        return [p.resolve() for p in shots if p.is_file()]

    default_dir = result_dir / "Shot_Videos" / "samples_separate"
    if default_dir.exists():
        shots = sorted(default_dir.glob("shot_*.mp4"), key=natural_key)
        if shots:
            return [p.resolve() for p in shots if p.is_file()]

    found = list(result_dir.glob("**/samples_separate/shot_*.mp4"))
    if not found:
        found = list(result_dir.glob("**/shot_*.mp4"))

    return sorted({p.resolve() for p in found if p.is_file()}, key=natural_key)


def ffprobe_has_audio(path: Path) -> bool:
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=codec_type",
        "-of", "csv=p=0",
        str(path),
    ]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return r.returncode == 0 and "audio" in r.stdout.lower()


def ffprobe_duration(path: Path) -> str:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        return "unknown"
    try:
        return f"{float(r.stdout.strip()):.2f}s"
    except Exception:
        return "unknown"


def video_filter(width: int, height: int, fps: int) -> str:
    return (
        f"fps={fps},"
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,"
        "setsar=1,format=yuv420p"
    )


def normalize_shot(
    src: Path,
    dst: Path,
    *,
    width: int,
    height: int,
    fps: int,
    crf: int,
    preset: str,
    audio_rate: int,
    audio_bitrate: str,
    verbose: bool,
):
    """
    统一单个 shot 的编码参数。
    没有音轨的片段会补一条静音音轨，避免最终拼接后音轨结构混乱。
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    vf = video_filter(width, height, fps)

    if ffprobe_has_audio(src):
        cmd = [
            "ffmpeg", "-y",
            "-i", str(src),
            "-vf", vf,
            "-c:v", "libx264",
            "-preset", preset,
            "-crf", str(crf),
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-ar", str(audio_rate),
            "-b:a", audio_bitrate,
            "-ac", "2",
            "-movflags", "+faststart",
            str(dst),
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-i", str(src),
            "-f", "lavfi",
            "-i", f"anullsrc=channel_layout=stereo:sample_rate={audio_rate}",
            "-vf", vf,
            "-shortest",
            "-c:v", "libx264",
            "-preset", preset,
            "-crf", str(crf),
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-ar", str(audio_rate),
            "-b:a", audio_bitrate,
            "-ac", "2",
            "-movflags", "+faststart",
            str(dst),
        ]

    run_cmd(cmd, verbose=verbose)


def write_concat_list(paths: List[Path], list_path: Path):
    lines = []
    for p in paths:
        escaped = p.resolve().as_posix().replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def concat_final(
    normalized: List[Path],
    output: Path,
    temp_dir: Path,
    *,
    width: int,
    height: int,
    fps: int,
    crf: int,
    preset: str,
    audio_rate: int,
    audio_bitrate: str,
    overwrite: bool,
    verbose: bool,
):
    output.parent.mkdir(parents=True, exist_ok=True)
    list_path = temp_dir / "concat_list.txt"
    write_concat_list(normalized, list_path)

    cmd = [
        "ffmpeg",
        "-y" if overwrite else "-n",
        "-f", "concat",
        "-safe", "0",
        "-i", str(list_path),
        "-vf", video_filter(width, height, fps),
        "-c:v", "libx264",
        "-preset", preset,
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-ar", str(audio_rate),
        "-b:a", audio_bitrate,
        "-ac", "2",
        "-movflags", "+faststart",
        str(output),
    ]
    run_cmd(cmd, verbose=verbose)


def default_output_path(result_dir: Path, output: Optional[str], output_name: str) -> Path:
    if output:
        return Path(output).expanduser().resolve()
    shot_videos_dir = result_dir / "Shot_Videos"
    if shot_videos_dir.exists():
        return (shot_videos_dir / output_name).resolve()
    return (result_dir / output_name).resolve()


def parse_args():
    parser = argparse.ArgumentParser(description="Merge shot videos into a compatible MP4.")
    parser.add_argument("--result_dir", type=str, required=True, help="某个结果目录，通常包含 Shot_Videos。")
    parser.add_argument("--shot_glob", type=str, default=None, help='自定义 shot 搜索规则，例如 "**/shot_*.mp4"。')
    parser.add_argument("--output", type=str, default=None, help="最终输出路径。")
    parser.add_argument("--output_name", type=str, default="final_video.mp4", help="未指定 --output 时的文件名。")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--preset", type=str, default="medium")
    parser.add_argument("--audio_rate", type=int, default=48000)
    parser.add_argument("--audio_bitrate", type=str, default="192k")
    parser.add_argument("--overwrite", action="store_true", default=False)
    parser.add_argument("--keep_temp", action="store_true", default=False)
    parser.add_argument("--verbose", action="store_true", default=False)
    return parser.parse_args()


def main():
    args = parse_args()
    check_tool("ffmpeg")
    check_tool("ffprobe")

    result_dir = Path(args.result_dir).expanduser().resolve()
    if not result_dir.exists():
        raise FileNotFoundError(f"result_dir 不存在: {result_dir}")
    if not result_dir.is_dir():
        raise NotADirectoryError(f"result_dir 不是目录: {result_dir}")

    output = default_output_path(result_dir, args.output, args.output_name)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"输出文件已存在: {output}，如需覆盖请加 --overwrite")

    shots = find_shots(result_dir, args.shot_glob)
    if not shots:
        raise FileNotFoundError(
            f"没有找到 shot 视频。可以尝试加：--shot_glob '**/shot_*.mp4'"
        )

    print("=" * 100)
    print(f"result_dir : {result_dir}")
    print(f"shot count : {len(shots)}")
    print(f"output     : {output}")
    print(f"encode     : mp4 + h264/libx264 + yuv420p + aac")
    print(f"video      : {args.width}x{args.height}, {args.fps}fps, crf={args.crf}")
    print(f"audio      : AAC, {args.audio_rate}Hz, {args.audio_bitrate}")
    print("=" * 100)

    for i, p in enumerate(shots):
        audio = "audio" if ffprobe_has_audio(p) else "no-audio"
        print(f"[{i:03d}] {p.name} | {ffprobe_duration(p)} | {audio}")

    temp_dir = output.parent / f".merge_tmp_{output.stem}"
    norm_dir = temp_dir / "normalized"
    norm_dir.mkdir(parents=True, exist_ok=True)

    normalized = []
    try:
        for i, shot in enumerate(shots):
            dst = norm_dir / f"{i:04d}_{shot.stem}.mp4"
            print(f"\n[Normalize {i + 1}/{len(shots)}] {shot.name}")
            normalize_shot(
                shot,
                dst,
                width=args.width,
                height=args.height,
                fps=args.fps,
                crf=args.crf,
                preset=args.preset,
                audio_rate=args.audio_rate,
                audio_bitrate=args.audio_bitrate,
                verbose=args.verbose,
            )
            normalized.append(dst)

        print("\n[Concat final]")
        concat_final(
            normalized,
            output,
            temp_dir,
            width=args.width,
            height=args.height,
            fps=args.fps,
            crf=args.crf,
            preset=args.preset,
            audio_rate=args.audio_rate,
            audio_bitrate=args.audio_bitrate,
            overwrite=args.overwrite,
            verbose=True,
        )

        print("\n" + "=" * 100)
        print(f"合并完成: {output}")
        print("=" * 100)

    finally:
        if not args.keep_temp and temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        print(f"\n[FFmpeg Error] returncode={e.returncode}", file=sys.stderr)
        sys.exit(e.returncode)
    except Exception as e:
        print(f"\n[Error] {e}", file=sys.stderr)
        sys.exit(1)
