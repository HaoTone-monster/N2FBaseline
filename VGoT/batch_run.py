#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
批量调用 videogen_of_thought_wan.py，自动遍历一个文件夹下的所有 .txt 小说文件。

在原有批量脚本基础上新增：
- --max_rounds
如果某些 txt 在本轮执行失败，则下一轮只重试失败的那些文件。
会一直断点续跑，直到：
1. 全部成功
2. 达到最大轮次

用法示例：

python batch_run_vgot_wan_retry.py \
  --input_dir /home/dancer/pro/novel2film/VideoGen-of-Thought/story \
  --output_root /home/dancer/pro/novel2film/VideoGen-of-Thought/story_outputs \
  --script_path /home/dancer/pro/novel2film/VideoGen-of-Thought/scripts/videogen_of_thought_wan.py \
  --num_shot 25 \
  --wan_resolution 1080P \
  --wan_duration 5 \
  --skip_existing \
  --max_rounds 3
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple


def parse_args():
    parser = argparse.ArgumentParser(description="Batch runner for videogen_of_thought_wan.py with retry rounds")

    parser.add_argument("--input_dir", type=str, required=True, help="包含 txt 小说文件的目录")
    parser.add_argument("--output_root", type=str, required=True, help="所有生成结果的根目录")
    parser.add_argument("--script_path", type=str, required=True, help="videogen_of_thought_wan.py 的路径")

    parser.add_argument("--python_bin", type=str, default=sys.executable, help="用于执行主脚本的 Python 路径")
    parser.add_argument("--num_shot", type=int, default=25)
    parser.add_argument("--wan_resolution", type=str, default="1080P")
    parser.add_argument("--wan_duration", type=int, default=5)

    parser.add_argument("--skip_existing", action="store_true", default=False, help="跳过已存在的结果")
    parser.add_argument("--recursive", action="store_true", default=False, help="递归扫描子目录中的 txt")
    parser.add_argument("--dry_run", action="store_true", default=False, help="只打印命令，不实际执行")

    # 新增：最大轮次
    parser.add_argument("--max_rounds", type=int, default=1, help="最大重试轮次。1 表示只跑一轮，不重试。")

    # 可选透传参数
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--wan_model", type=str, default=None)
    parser.add_argument("--wan_seed", type=int, default=None)
    parser.add_argument("--wan_api_key", type=str, default=None)
    parser.add_argument("--gemini_base_url", type=str, default=None)
    parser.add_argument("--gemini_llm_model", type=str, default=None)
    parser.add_argument("--gemini_vlm_model", type=str, default=None)
    parser.add_argument("--gemini_image_model", type=str, default=None)

    return parser.parse_args()


def build_command(args, txt_path: Path, output_root: Path):
    story_name = txt_path.stem
    base_path = output_root / story_name

    cmd = [
        args.python_bin,
        str(Path(args.script_path).resolve()),
        "--novel_txt", str(txt_path.resolve()),
        "--story_name", story_name,
        "--num_shot", str(args.num_shot),
        "--wan_resolution", str(args.wan_resolution),
        "--wan_duration", str(args.wan_duration),
        "--base_path", str(base_path),
    ]

    if args.skip_existing:
        cmd.append("--skip_existing")

    if args.seed is not None:
        cmd += ["--seed", str(args.seed)]

    if args.wan_model:
        cmd += ["--wan_model", args.wan_model]

    if args.wan_seed is not None:
        cmd += ["--wan_seed", str(args.wan_seed)]

    if args.wan_api_key:
        cmd += ["--wan_api_key", args.wan_api_key]

    if args.gemini_base_url:
        cmd += ["--gemini_base_url", args.gemini_base_url]

    if args.gemini_llm_model:
        cmd += ["--gemini_llm_model", args.gemini_llm_model]

    if args.gemini_vlm_model:
        cmd += ["--gemini_vlm_model", args.gemini_vlm_model]

    if args.gemini_image_model:
        cmd += ["--gemini_image_model", args.gemini_image_model]

    return cmd


def find_txt_files(input_dir: Path, recursive: bool):
    if recursive:
        return sorted(input_dir.rglob("*.txt"))
    return sorted(input_dir.glob("*.txt"))


def run_one_round(args, txt_files: List[Path], output_root: Path, round_idx: int, total_rounds: int) -> Tuple[int, List[Tuple[Path, int]]]:
    print(f"\n===== 第 {round_idx}/{total_rounds} 轮开始，共 {len(txt_files)} 个待处理文件 =====")
    print("=" * 100)

    success = 0
    failed: List[Tuple[Path, int]] = []

    for idx, txt_path in enumerate(txt_files, start=1):
        cmd = build_command(args, txt_path, output_root)

        print(f"[Round {round_idx}/{total_rounds}] [{idx}/{len(txt_files)}] 正在处理: {txt_path.name}")
        print("命令:")
        print(" ".join(f'"{c}"' if " " in c else c for c in cmd))
        print("-" * 100)

        if args.dry_run:
            success += 1
            continue

        try:
            subprocess.run(cmd, check=True)
            success += 1
            print(f"[OK] {txt_path.name}")
        except subprocess.CalledProcessError as e:
            failed.append((txt_path, e.returncode))
            print(f"[FAILED] {txt_path.name}  returncode={e.returncode}")
        except Exception as e:
            failed.append((txt_path, -1))
            print(f"[FAILED] {txt_path.name}  error={e}")

        print("=" * 100)

    return success, failed


def main():
    args = parse_args()

    if args.max_rounds < 1:
        raise ValueError("--max_rounds 必须 >= 1")

    input_dir = Path(args.input_dir).resolve()
    output_root = Path(args.output_root).resolve()
    script_path = Path(args.script_path).resolve()

    if not input_dir.exists():
        raise FileNotFoundError(f"input_dir 不存在: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"input_dir 不是目录: {input_dir}")
    if not script_path.exists():
        raise FileNotFoundError(f"script_path 不存在: {script_path}")

    output_root.mkdir(parents=True, exist_ok=True)

    all_txt_files = find_txt_files(input_dir, args.recursive)
    if not all_txt_files:
        print(f"没有在 {input_dir} 下找到任何 .txt 文件")
        return

    print(f"共找到 {len(all_txt_files)} 个 txt 文件")
    print(f"最大轮次: {args.max_rounds}")
    print("=" * 100)

    pending_files = list(all_txt_files)
    total_success = set()
    final_failed: List[Tuple[Path, int]] = []

    for round_idx in range(1, args.max_rounds + 1):
        if not pending_files:
            print("所有文件都已成功完成，提前结束。")
            break

        _, failed = run_one_round(args, pending_files, output_root, round_idx, args.max_rounds)

        round_success_files = {p for p in pending_files} - {p for p, _ in failed}
        total_success.update(round_success_files)

        print(f"第 {round_idx} 轮结束：成功 {len(round_success_files)} / {len(pending_files)}")

        if not failed:
            pending_files = []
            final_failed = []
            print("本轮全部成功，无需继续重试。")
            break

        pending_files = [p for p, _ in failed]
        final_failed = failed

        if round_idx < args.max_rounds:
            print(f"下一轮将只重试失败的 {len(pending_files)} 个文件：")
            for p, code in failed:
                print(f"  - {p.name} (returncode={code})")
            if not args.dry_run:
                time.sleep(2)

    print("\n" + "=" * 100)
    print(f"总文件数：{len(all_txt_files)}")
    print(f"最终成功：{len(total_success)}")
    print(f"最终失败：{len(final_failed)}")

    if final_failed:
        print("最终失败列表：")
        for path, code in final_failed:
            print(f"  - {path.name} (returncode={code})")
        sys.exit(1)
    else:
        print("全部任务成功完成。")


if __name__ == "__main__":
    main()
