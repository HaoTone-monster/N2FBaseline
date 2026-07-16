import argparse
import re
import shutil
import subprocess
from pathlib import Path
from typing import List


FINAL_KEYWORDS = [
    "final",
    "merged",
    "combined",
    "complete",
    "concat",
    "movie",
    "output",
]

TARGET_FPS = 24
TARGET_WIDTH = 1920
TARGET_HEIGHT = 1080
TARGET_SR = 48000
TARGET_SIZE = f"{TARGET_WIDTH}x{TARGET_HEIGHT}"
TARGET_CHANNEL_LAYOUT = "stereo"
TARGET_AUDIO_BITRATE = "192k"
TARGET_CRF = "18"


def natural_key(path: Path):
    text = str(path)
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", text)]


def is_probably_final_video(path: Path) -> bool:
    name = path.name.lower()
    return any(k in name for k in FINAL_KEYWORDS)


def ffconcat_escape(path: Path) -> str:
    s = str(path.resolve())
    return s.replace("'", "'\''")


def resolve_ffmpeg_exe() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg

    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        ffmpeg = get_ffmpeg_exe()
        if ffmpeg:
            return ffmpeg
    except Exception:
        pass

    raise RuntimeError("未找到 ffmpeg，请先安装 ffmpeg 或 imageio-ffmpeg。")


def collect_clips(novel_dir: Path, clip_glob: str):
    clips = []

    for p in novel_dir.glob(clip_glob):
        if not p.is_file():
            continue
        if p.suffix.lower() != ".mp4":
            continue
        if is_probably_final_video(p):
            continue
        try:
            if p.stat().st_size <= 1024:
                continue
        except OSError:
            continue
        clips.append(p)

    return sorted(clips, key=natural_key)


def has_audio_stream(ffmpeg: str, input_path: Path) -> bool:
    proc = subprocess.run(
        [ffmpeg, "-i", str(input_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return "Audio:" in proc.stderr


def ffmpeg_normalize_shot(ffmpeg: str, input_path: Path, output_path: Path) -> bool:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and output_path.stat().st_size > 1024:
        return True

    audio_exists = has_audio_stream(ffmpeg, input_path)

    if audio_exists:
        filter_complex = (
            f"[0:v]scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=decrease,"
            f"pad={TARGET_WIDTH}:{TARGET_HEIGHT}:(ow-iw)/2:(oh-ih)/2,"
            f"fps={TARGET_FPS},format=yuv420p[v]"
        )
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(input_path),
            "-vf",
            f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=decrease,pad={TARGET_WIDTH}:{TARGET_HEIGHT}:(ow-iw)/2:(oh-ih)/2,fps={TARGET_FPS},format=yuv420p",
            "-af",
            f"aresample={TARGET_SR},aformat=sample_rates={TARGET_SR}:channel_layouts={TARGET_CHANNEL_LAYOUT}",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            TARGET_CRF,
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            TARGET_AUDIO_BITRATE,
            "-ar",
            str(TARGET_SR),
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    else:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(input_path),
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=channel_layout={TARGET_CHANNEL_LAYOUT}:sample_rate={TARGET_SR}",
            "-filter_complex",
            (
                f"[0:v]scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=decrease,"
                f"pad={TARGET_WIDTH}:{TARGET_HEIGHT}:(ow-iw)/2:(oh-ih)/2,"
                f"fps={TARGET_FPS},format=yuv420p[v]"
            ),
            "-map",
            "[v]",
            "-map",
            "1:a",
            "-shortest",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            TARGET_CRF,
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            TARGET_AUDIO_BITRATE,
            "-ar",
            str(TARGET_SR),
            "-movflags",
            "+faststart",
            str(output_path),
        ]

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"[FAILED] 归一化 shot 失败：{input_path}")
        print(f"[ERROR] {repr(e)}")
        return False

    return output_path.exists() and output_path.stat().st_size > 1024


def normalize_clips(ffmpeg: str, novel_dir: Path, clips: List[Path]) -> List[Path]:
    normalized_dir = novel_dir / "_normalized_shots"
    normalized_dir.mkdir(parents=True, exist_ok=True)

    normalized_clips = []
    for clip in clips:
        rel_name = clip.relative_to(novel_dir).as_posix().replace("/", "__")
        normalized_path = normalized_dir / f"{rel_name}"
        ok = ffmpeg_normalize_shot(ffmpeg, clip, normalized_path)
        if not ok:
            raise RuntimeError(f"shot 归一化失败：{clip}")
        normalized_clips.append(normalized_path)

    return normalized_clips


def merge_one_novel(
    novel_dir: Path,
    clip_glob: str,
    output_name: str,
    overwrite: bool,
):
    novel_dir = novel_dir.resolve()

    if not novel_dir.exists():
        print(f"[SKIP] 目录不存在：{novel_dir}")
        return False

    output_path = novel_dir / output_name

    if output_path.exists() and not overwrite:
        print(f"[SKIP] 已存在最终视频：{output_path}")
        return True

    clips = collect_clips(novel_dir, clip_glob)

    if not clips:
        print(f"[FAILED] 没找到中间视频：{novel_dir}")
        print(f"[HINT] 当前 clip_glob = {clip_glob}")
        return False

    print("=" * 80)
    print(f"[MERGE] {novel_dir}")
    print(f"[CLIPS] 找到 {len(clips)} 个中间视频")
    for i, clip in enumerate(clips, start=1):
        print(f"  {i:03d}. {clip.relative_to(novel_dir)}")
    print(f"[OUTPUT] {output_path}")
    print("=" * 80)

    ffmpeg = resolve_ffmpeg_exe()
    normalized_clips = normalize_clips(ffmpeg, novel_dir, clips)

    list_path = novel_dir / "_concat_list_normalized.txt"
    with open(list_path, "w", encoding="utf-8") as f:
        for clip in normalized_clips:
            f.write(f"file '{ffconcat_escape(clip)}'\n")

    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_path),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        TARGET_CRF,
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        TARGET_AUDIO_BITRATE,
        "-ar",
        str(TARGET_SR),
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    print("[CMD]", " ".join(cmd))

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"[FAILED] ffmpeg 拼接失败：{novel_dir}")
        print(f"[ERROR] {repr(e)}")
        return False

    if not output_path.exists() or output_path.stat().st_size <= 1024:
        print(f"[FAILED] 输出视频不存在或太小：{output_path}")
        return False

    print(f"[DONE] 拼接完成：{output_path}")
    return True


def discover_novel_dirs(input_root: Path) -> List[Path]:
    return sorted(
        [p for p in input_root.rglob("*") if p.is_dir() and (p / "shots").exists()],
        key=natural_key,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Normalize ViMax shots first, then merge them into stable final videos."
    )

    parser.add_argument(
        "--novel_dir",
        type=str,
        default=None,
        help="单个小说输出目录，例如 final_output/medium/听风小院",
    )

    parser.add_argument(
        "--input_root",
        type=str,
        default=str(Path("final_output").resolve()),
        help="批量小说输出根目录，例如 final_output。会递归遍历 level/小说名。",
    )

    parser.add_argument(
        "--clip_glob",
        type=str,
        default="**/video.mp4",
        help="中间视频匹配规则。ViMax 常见是 **/video.mp4。",
    )

    parser.add_argument(
        "--output_name",
        type=str,
        default="final_video.mp4",
        help="合成后的最终视频文件名。",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="如果 final_video.mp4 已存在，是否覆盖。",
    )

    args = parser.parse_args()

    if args.novel_dir is None and args.input_root is None:
        raise ValueError("必须指定 --novel_dir 或 --input_root 其中一个。")

    success = 0
    failed = 0

    if args.novel_dir is not None:
        ok = merge_one_novel(
            novel_dir=Path(args.novel_dir),
            clip_glob=args.clip_glob,
            output_name=args.output_name,
            overwrite=args.overwrite,
        )
        success += int(ok)
        failed += int(not ok)

    if args.input_root is not None:
        input_root = Path(args.input_root).resolve()
        novel_dirs = discover_novel_dirs(input_root)

        print(f"[INFO] 批量模式，找到 {len(novel_dirs)} 个小说目录。")

        for novel_dir in novel_dirs:
            ok = merge_one_novel(
                novel_dir=novel_dir,
                clip_glob=args.clip_glob,
                output_name=args.output_name,
                overwrite=args.overwrite,
            )
            success += int(ok)
            failed += int(not ok)

    print()
    print("=" * 80)
    print("[SUMMARY]")
    print(f"成功：{success}")
    print(f"失败：{failed}")
    print("=" * 80)


if __name__ == "__main__":
    main()
