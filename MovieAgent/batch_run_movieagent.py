#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple


def sanitize_name(name: str) -> str:
    return name.strip().replace(" ", "_")


def run_cmd(cmd: List[str], cwd: Path | None = None, env: dict | None = None) -> None:
    print("\n[CMD]")
    print(" ".join(cmd))
    if cwd is not None:
        print(f"[CWD] {cwd}")
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="批量生成 MovieAgent 数据并批量运行 MovieAgent")

    parser.add_argument("--novels-dir", type=str, required=True, help="存放 txt 小说的文件夹")
    parser.add_argument(
        "--project-root",
        type=str,
        default="/home/dancer/pro/novel2film/MovieAgent-main",
        help="项目根目录，例如 /home/dancer/pro/novel2film/MovieAgent-main",
    )
    parser.add_argument("--data-root", type=str, default=None, help="生成的数据目录根路径，默认 <project-root>/data")
    parser.add_argument(
        "--generator-script",
        type=str,
        default=None,
        help="生成输入数据的脚本路径，默认 <project-root>/data/generate.py",
    )
    parser.add_argument(
        "--movieagent-dir",
        type=str,
        default=None,
        help="MovieAgent 运行目录，默认 <project-root>/movie_agent",
    )
    parser.add_argument(
        "--runner-script",
        type=str,
        default="run_movieagent_gemini.py",
        help="在 movieagent-dir 下执行的脚本名，默认 run_movieagent_gemini.py",
    )

    parser.add_argument("--python-generate", type=str, default=sys.executable, help="执行 generate.py 使用的 Python")
    parser.add_argument("--python-movieagent", type=str, default="python3", help="执行 run_movieagent_gemini.py 使用的 Python")

    parser.add_argument("--cuda-visible-devices", type=str, default="0")
    parser.add_argument("--LLM", type=str, default="gemini-3.1-pro-preview")
    parser.add_argument("--gen_model", type=str, default="NanoBanana")
    parser.add_argument("--audio_model", type=str, default="VALL-E")
    parser.add_argument("--talk_model", type=str, default="Hallo2")
    parser.add_argument("--Image2Video", type=str, default="WAN27")

    parser.add_argument(
        "--generate-extra-args",
        type=str,
        nargs="*",
        default=[],
        help="额外传给 generate.py 的参数，例如 --base-url ... --text-model ...",
    )

    parser.add_argument("--skip-generate-if-exists", action="store_true")
    parser.add_argument("--skip-movieagent-if-final-exists", action="store_true")
    parser.add_argument("--print-paths-only", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")

    return parser.parse_args()


def discover_txt_files(novels_dir: Path) -> List[Path]:
    return sorted([p for p in novels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"])


def build_paths(args: argparse.Namespace, novel_file: Path) -> Tuple[Path, Path, Path, Path]:
    project_root = Path(args.project_root).resolve()
    data_root = Path(args.data_root).resolve() if args.data_root else (project_root / "data")
    generator_script = Path(args.generator_script).resolve() if args.generator_script else (project_root / "data" / "generate.py")
    movieagent_dir = Path(args.movieagent_dir).resolve() if args.movieagent_dir else (project_root / "movie_agent")

    novel_name = sanitize_name(novel_file.stem)
    output_dir = data_root / novel_name
    script_path = output_dir / "script_synopsis.json"
    character_photo_path = output_dir / "character_list"

    return generator_script, movieagent_dir, script_path, character_photo_path


def run_generate(args: argparse.Namespace, generator_script: Path, novel_file: Path, output_dir: Path) -> None:
    cmd = [
        args.python_generate,
        str(generator_script),
        "--novel",
        str(novel_file.resolve()),
        "--output-dir",
        str(output_dir.resolve()),
    ]
    if args.generate_extra_args:
        cmd.extend(args.generate_extra_args)
    run_cmd(cmd)


def run_movieagent(args: argparse.Namespace, movieagent_dir: Path, script_path: Path, character_photo_path: Path) -> None:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    cmd = [
        args.python_movieagent,
        args.runner_script,
        "--script_path",
        str(script_path.resolve()),
        "--character_photo_path",
        str(character_photo_path.resolve()),
        "--LLM",
        args.LLM,
        "--gen_model",
        args.gen_model,
        "--audio_model",
        args.audio_model,
        "--talk_model",
        args.talk_model,
        "--Image2Video",
        args.Image2Video,
    ]
    run_cmd(cmd, cwd=movieagent_dir, env=env)


def model_config_name(llm: str, gen_model: str, image2video: str) -> str:
    return f"{llm}_{gen_model}_{image2video}"


def expected_result_root(movieagent_dir: Path, script_path: Path, llm: str, gen_model: str, image2video: str) -> Path:
    folder_name = script_path.parent.name
    model_config = model_config_name(llm, gen_model, image2video)
    return (movieagent_dir / "output" / "new" / folder_name / model_config).resolve()


def expected_final_video(movieagent_dir: Path, script_path: Path, llm: str, gen_model: str, image2video: str) -> Path:
    return expected_result_root(movieagent_dir, script_path, llm, gen_model, image2video) / "video" / "final_video.mp4"


def expected_step3_json(movieagent_dir: Path, script_path: Path, llm: str, gen_model: str, image2video: str) -> Path:
    return expected_result_root(movieagent_dir, script_path, llm, gen_model, image2video) / "Step_3_shot_results.json"


def print_path_summary(movieagent_dir: Path, script_path: Path, character_photo_path: Path, llm: str, gen_model: str, image2video: str) -> None:
    result_root = expected_result_root(movieagent_dir, script_path, llm, gen_model, image2video)
    final_video = expected_final_video(movieagent_dir, script_path, llm, gen_model, image2video)
    step3_json = expected_step3_json(movieagent_dir, script_path, llm, gen_model, image2video)

    print("[PATHS]")
    print(f"script_path          : {script_path}")
    print(f"character_photo_path : {character_photo_path}")
    print(f"result_root          : {result_root}")
    print(f"step3_json           : {step3_json}")
    print(f"final_video          : {final_video}")


def main() -> None:
    args = parse_args()

    novels_dir = Path(args.novels_dir).resolve()
    if not novels_dir.exists():
        raise FileNotFoundError(f"小说目录不存在: {novels_dir}")

    txt_files = discover_txt_files(novels_dir)
    if not txt_files:
        raise RuntimeError(f"在目录中没有找到 .txt 文件: {novels_dir}")

    success = 0
    failed = 0

    for idx, novel_file in enumerate(txt_files, start=1):
        print("\n" + "=" * 100)
        print(f"[{idx}/{len(txt_files)}] 处理小说: {novel_file.name}")

        try:
            generator_script, movieagent_dir, script_path, character_photo_path = build_paths(args, novel_file)
            output_dir = script_path.parent

            if not generator_script.exists():
                raise FileNotFoundError(f"generate.py 不存在: {generator_script}")
            if not movieagent_dir.exists():
                raise FileNotFoundError(f"movieagent 目录不存在: {movieagent_dir}")
            runner_script_path = movieagent_dir / args.runner_script
            if not runner_script_path.exists():
                raise FileNotFoundError(f"runner 脚本不存在: {runner_script_path}")

            print_path_summary(
                movieagent_dir=movieagent_dir,
                script_path=script_path,
                character_photo_path=character_photo_path,
                llm=args.LLM,
                gen_model=args.gen_model,
                image2video=args.Image2Video,
            )

            if args.print_paths_only:
                success += 1
                continue

            need_generate = True
            if args.skip_generate_if_exists:
                if script_path.exists() and character_photo_path.exists():
                    need_generate = False
                    print(f"[跳过 generate] 已存在: {script_path} 和 {character_photo_path}")

            if need_generate:
                output_dir.mkdir(parents=True, exist_ok=True)
                run_generate(args, generator_script, novel_file, output_dir)

            if not script_path.exists():
                raise FileNotFoundError(f"生成后未找到 script_synopsis.json: {script_path}")
            if not character_photo_path.exists():
                raise FileNotFoundError(f"生成后未找到 character_list: {character_photo_path}")

            final_video = expected_final_video(
                movieagent_dir=movieagent_dir,
                script_path=script_path,
                llm=args.LLM,
                gen_model=args.gen_model,
                image2video=args.Image2Video,
            )
            if args.skip_movieagent_if_final_exists and final_video.exists() and final_video.stat().st_size > 1024:
                print(f"[跳过 MovieAgent] 已存在最终视频: {final_video}")
                success += 1
                continue

            run_movieagent(args, movieagent_dir, script_path, character_photo_path)

            success += 1
            print(f"[完成] {novel_file.name}")

        except Exception as exc:
            failed += 1
            print(f"[失败] {novel_file.name}: {exc}")
            if not args.continue_on_error:
                raise

    print("\n" + "=" * 100)
    print("批量处理结束")
    print(f"成功: {success}")
    print(f"失败: {failed}")


if __name__ == "__main__":
    main()
