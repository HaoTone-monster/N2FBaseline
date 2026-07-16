import argparse
import asyncio
import copy
import re
from pathlib import Path

import yaml

from pipelines.script2video_pipeline import Script2VideoPipeline
from tools.render_backend import RenderBackend
from utils.gemini_client_chat_model import GeminiClientChatModel


STYLE = """
High-quality 2D anime feature film style, Ghibli-style character design,
warm color palette, detailed backgrounds, expressive character animation,
cinematic composition, and storytelling that captures the emotional depth of the script.
Must be Ghibli-style, no photorealism, no live-action look, no realistic skin texture.
Use anime-style faces, anime-style eyes, clean cel-shading, stylized line art,
and consistent animated-film character design across all shots.
""".strip()


USER_REQUIREMENT = """
There is no limitation on the number of shots in the video.
The content must be consistent with the script, faithfully depicting the story,
characters, and emotions conveyed in the script.

Each scene should be carefully crafted to capture the essence of the narrative,
with attention to detail in character expressions, backgrounds, and overall atmosphere.

The entire film must remain in a consistent 2D anime movie style.
No photorealism, no live-action look, no realistic skin texture.
Use anime-style faces, anime-style eyes, clean cel-shading, stylized line art,
and consistent animated-film character design across all shots.
""".strip()


DEFAULT_FINAL_VIDEO_PATTERNS = [
    "**/final*.mp4",
    "**/*final*.mp4",
    "**/result*.mp4",
    "**/*result*.mp4",
    "**/output*.mp4",
    "**/*output*.mp4",
    "**/movie*.mp4",
    "**/*movie*.mp4",
    "**/merged*.mp4",
    "**/*merged*.mp4",
    "**/combined*.mp4",
    "**/*combined*.mp4",
]


def safe_dir_name(name: str) -> str:
    name = name.strip()
    name = re.sub(r'[\\/:*?"<>|]', "_", name)
    name = re.sub(r"\s+", "_", name)
    return name or "untitled"


def read_txt_file(txt_path: Path) -> str:
    encodings = ["utf-8-sig", "utf-8", "gbk", "gb18030"]

    last_error = None
    for enc in encodings:
        try:
            return txt_path.read_text(encoding=enc)
        except UnicodeDecodeError as e:
            last_error = e

    raise RuntimeError(f"无法读取文件编码：{txt_path}，最后错误：{last_error}")


def collect_txt_files(novel_dir: Path, recursive: bool = False):
    pattern = "**/*.txt" if recursive else "*.txt"
    return sorted([p for p in novel_dir.glob(pattern) if p.is_file()])


def parse_glob_patterns(pattern_text: str | None):
    """
    支持命令行传入多个 pattern，例如：
    --final_video_glob "**/final*.mp4,**/output*.mp4"
    """
    if not pattern_text:
        return DEFAULT_FINAL_VIDEO_PATTERNS

    patterns = []
    for item in pattern_text.split(","):
        item = item.strip()
        if item:
            patterns.append(item)

    return patterns or DEFAULT_FINAL_VIDEO_PATTERNS


def find_final_video(
    working_dir: Path,
    patterns: list[str],
    min_video_size_mb: float = 1.0,
    fallback_largest_mp4: bool = False,
):
    """
    检测最终视频是否存在。

    优先按照 final/result/output/movie/merged/combined 等名字找。
    如果 fallback_largest_mp4=True，则在找不到常见最终视频名时，
    会退而求其次选择目录下最大的 mp4。

    返回：
    - Path: 找到的视频路径
    - None: 没找到合格视频
    """
    if not working_dir.exists():
        return None

    min_bytes = int(min_video_size_mb * 1024 * 1024)
    candidates = []

    for pattern in patterns:
        for p in working_dir.glob(pattern):
            if p.is_file() and p.suffix.lower() == ".mp4":
                try:
                    size = p.stat().st_size
                except OSError:
                    continue

                if size >= min_bytes:
                    candidates.append(p)

    if candidates:
        candidates = sorted(
            candidates,
            key=lambda x: x.stat().st_size,
            reverse=True,
        )
        return candidates[0]

    if fallback_largest_mp4:
        all_mp4 = []
        for p in working_dir.glob("**/*.mp4"):
            if p.is_file():
                try:
                    size = p.stat().st_size
                except OSError:
                    continue

                if size >= min_bytes:
                    all_mp4.append(p)

        if all_mp4:
            all_mp4 = sorted(
                all_mp4,
                key=lambda x: x.stat().st_size,
                reverse=True,
            )
            return all_mp4[0]

    return None


async def run_one_novel(
    txt_path: Path,
    base_config: dict,
    output_root: Path,
    skip_existing: bool = False,
    final_video_patterns: list[str] | None = None,
    min_video_size_mb: float = 1.0,
    fallback_largest_mp4: bool = False,
):
    novel_name = safe_dir_name(txt_path.stem)
    novel_working_dir = output_root / novel_name
    novel_working_dir.mkdir(parents=True, exist_ok=True)

    final_video_patterns = final_video_patterns or DEFAULT_FINAL_VIDEO_PATTERNS

    existing_final_video = find_final_video(
        working_dir=novel_working_dir,
        patterns=final_video_patterns,
        min_video_size_mb=min_video_size_mb,
        fallback_largest_mp4=fallback_largest_mp4,
    )

    if skip_existing and existing_final_video is not None:
        print(f"[SKIP] {txt_path.name} 已检测到最终视频，跳过。")
        print(f"[VIDEO] {existing_final_video}")
        return {
            "txt": str(txt_path),
            "working_dir": str(novel_working_dir),
            "final_video": str(existing_final_video),
            "status": "skipped",
        }

    script = read_txt_file(txt_path).strip()
    if not script:
        print(f"[SKIP] {txt_path.name} 是空文件，跳过。")
        return {
            "txt": str(txt_path),
            "working_dir": str(novel_working_dir),
            "final_video": None,
            "status": "empty",
        }

    config = copy.deepcopy(base_config)
    config["working_dir"] = str(novel_working_dir)

    print("=" * 80)
    print(f"[START] 小说：{txt_path.name}")
    print(f"[SCRIPT] {txt_path}")
    print(f"[OUTPUT] {novel_working_dir}")
    print("=" * 80)

    chat_model = GeminiClientChatModel(**config["chat_model"]["init_args"])
    backend = RenderBackend.from_config(config)

    pipeline = Script2VideoPipeline(
        chat_model=chat_model,
        image_generator=backend.image_generator,
        video_generator=backend.video_generator,
        working_dir=config["working_dir"],
    )

    await pipeline(
        script=script,
        user_requirement=USER_REQUIREMENT,
        style=STYLE,
    )

    final_video = find_final_video(
        working_dir=novel_working_dir,
        patterns=final_video_patterns,
        min_video_size_mb=min_video_size_mb,
        fallback_largest_mp4=fallback_largest_mp4,
    )

    if final_video is None:
        print(f"[FAILED] {txt_path.name} pipeline 已结束，但没有检测到最终视频。")
        print(f"[HINT] 输出目录：{novel_working_dir}")
        return {
            "txt": str(txt_path),
            "working_dir": str(novel_working_dir),
            "final_video": None,
            "status": "failed",
            "error": "pipeline_finished_but_final_video_not_found",
        }

    print(f"[DONE] {txt_path.name} 生成完成。")
    print(f"[VIDEO] {final_video}")

    return {
        "txt": str(txt_path),
        "working_dir": str(novel_working_dir),
        "final_video": str(final_video),
        "status": "done",
    }


async def main():
    parser = argparse.ArgumentParser(
        description="Batch run ViMax Script2VideoPipeline for all txt novels in a folder."
    )

    parser.add_argument(
        "--novel_dir",
        type=str,
        required=True,
        help="存放小说 txt 的文件夹路径。",
    )

    parser.add_argument(
        "--config_path",
        type=str,
        default="configs/script2video.yaml",
        help="ViMax 的 script2video 配置文件路径。",
    )

    parser.add_argument(
        "--output_root",
        type=str,
        default=None,
        help="批量输出根目录。如果不填，就使用 config 里的 working_dir。",
    )

    parser.add_argument(
        "--recursive",
        action="store_true",
        help="是否递归读取 novel_dir 下子文件夹里的 txt。",
    )

    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="只有检测到最终视频存在时，才跳过。",
    )

    parser.add_argument(
        "--final_video_glob",
        type=str,
        default=None,
        help=(
            "最终视频匹配规则，多个规则用英文逗号隔开。"
            "例如：\"**/final*.mp4,**/output*.mp4\"。"
            "不填则使用默认规则。"
        ),
    )

    parser.add_argument(
        "--min_video_size_mb",
        type=float,
        default=1.0,
        help="最终视频最小文件大小，单位 MB。小于这个大小会被认为不是有效视频。",
    )

    parser.add_argument(
        "--fallback_largest_mp4",
        action="store_true",
        help=(
            "如果找不到 final/result/output 等命名的视频，"
            "就选择输出目录下最大的 mp4 作为最终视频。"
            "注意：这可能会把某个 clip 误判成最终视频。"
        ),
    )

    args = parser.parse_args()

    novel_dir = Path(args.novel_dir).expanduser().resolve()
    config_path = Path(args.config_path).expanduser().resolve()

    if not novel_dir.exists():
        raise FileNotFoundError(f"小说文件夹不存在：{novel_dir}")

    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在：{config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        base_config = yaml.safe_load(f)

    if args.output_root is None:
        output_root = Path(base_config["working_dir"]).expanduser().resolve()
    else:
        output_root = Path(args.output_root).expanduser().resolve()

    output_root.mkdir(parents=True, exist_ok=True)

    txt_files = collect_txt_files(novel_dir, recursive=args.recursive)

    if not txt_files:
        raise RuntimeError(f"没有在该目录下找到 txt 小说文件：{novel_dir}")

    final_video_patterns = parse_glob_patterns(args.final_video_glob)

    print(f"[INFO] 配置文件：{config_path}")
    print(f"[INFO] 小说目录：{novel_dir}")
    print(f"[INFO] 输出根目录：{output_root}")
    print(f"[INFO] 共找到 {len(txt_files)} 个 txt 文件。")
    print(f"[INFO] 最终视频匹配规则：{final_video_patterns}")
    print(f"[INFO] 最小视频大小：{args.min_video_size_mb} MB")
    print(f"[INFO] fallback_largest_mp4：{args.fallback_largest_mp4}")

    results = []

    for idx, txt_path in enumerate(txt_files, start=1):
        print(f"\n[PROGRESS] {idx}/{len(txt_files)}")

        try:
            result = await run_one_novel(
                txt_path=txt_path,
                base_config=base_config,
                output_root=output_root,
                skip_existing=args.skip_existing,
                final_video_patterns=final_video_patterns,
                min_video_size_mb=args.min_video_size_mb,
                fallback_largest_mp4=args.fallback_largest_mp4,
            )
            results.append(result)

        except Exception as e:
            print(f"[ERROR] {txt_path.name} 生成失败：{repr(e)}")
            results.append(
                {
                    "txt": str(txt_path),
                    "working_dir": str(output_root / safe_dir_name(txt_path.stem)),
                    "final_video": None,
                    "status": "failed",
                    "error": repr(e),
                }
            )

    print("\n" + "=" * 80)
    print("[SUMMARY] 批量生成结束")
    print("=" * 80)

    done_count = sum(1 for r in results if r["status"] == "done")
    skip_count = sum(1 for r in results if r["status"] == "skipped")
    empty_count = sum(1 for r in results if r["status"] == "empty")
    fail_count = sum(1 for r in results if r["status"] == "failed")

    print(f"成功：{done_count}")
    print(f"跳过：{skip_count}")
    print(f"空文件：{empty_count}")
    print(f"失败：{fail_count}")

    print("\n成功或跳过的视频：")
    for r in results:
        if r["status"] in ["done", "skipped"]:
            print(f"- {Path(r['txt']).name}")
            print(f"  video: {r['final_video']}")

    if fail_count > 0:
        print("\n失败列表：")
        for r in results:
            if r["status"] == "failed":
                print(f"- {r['txt']}")
                print(f"  working_dir: {r['working_dir']}")
                print(f"  error: {r.get('error')}")


if __name__ == "__main__":
    asyncio.run(main())