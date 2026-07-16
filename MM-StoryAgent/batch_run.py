import argparse
import copy
import subprocess
import sys
from pathlib import Path

import yaml


def load_yaml(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_yaml(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, allow_unicode=True, sort_keys=False)


def is_video_success(story_dir: Path, min_size_bytes: int = 1024) -> bool:
    """
    判断一个小说任务是否成功：
    只看 output.mp4 是否存在且大小大于最小阈值
    """
    output_video = story_dir / "output.mp4"
    return output_video.exists() and output_video.stat().st_size >= min_size_bytes


def build_config(template_cfg: dict, novel_txt: Path, output_root: Path, mode: str):
    cfg = copy.deepcopy(template_cfg)

    story_name = novel_txt.stem
    story_dir = output_root / story_name

    # 统一输出目录，保证断点续跑目录固定
    cfg["story_dir"] = str(story_dir)
    cfg.setdefault("video_compose", {}).setdefault("params", {})["story_dir"] = str(story_dir)

    story_params = cfg.setdefault("story_writer", {}).setdefault("params", {})

    if mode == "novel_path":
        story_params["novel_path"] = str(novel_txt)
    elif mode == "inline":
        novel_text = novel_txt.read_text(encoding="utf-8", errors="ignore")
        story_params["story_topic"] = novel_text
        story_params["novel_text"] = novel_text
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    # 断点续跑开关
    cfg["reuse_story"] = True
    cfg["skip_existing_assets"] = True
    cfg["skip_existing_video"] = True
    cfg.setdefault("image_generation", {}).setdefault("cfg", {})["skip_existing"] = True

    return cfg, story_dir


def run_one(
    novel_txt: Path,
    template_cfg: dict,
    output_root: Path,
    run_py: Path,
    tmp_cfg_dir: Path,
    mode: str,
):
    cfg, story_dir = build_config(
        template_cfg=template_cfg,
        novel_txt=novel_txt,
        output_root=output_root,
        mode=mode,
    )

    tmp_cfg_path = tmp_cfg_dir / f"{novel_txt.stem}.yaml"
    save_yaml(cfg, tmp_cfg_path)

    cmd = [
        sys.executable,
        str(run_py),
        "-c",
        str(tmp_cfg_path),
    ]

    print("[CMD]", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"[FAIL] subprocess failed: {novel_txt.name}, returncode={e.returncode}")

    # 不管 subprocess 返回码如何，最终都以 output.mp4 是否存在为准
    return is_video_success(story_dir), story_dir


def count_successes(txt_files, output_root: Path):
    success_files = []
    failed_files = []

    for txt in txt_files:
        story_dir = output_root / txt.stem
        if is_video_success(story_dir):
            success_files.append(txt)
        else:
            failed_files.append(txt)

    return success_files, failed_files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--template_config", type=str, required=True, help="模板 YAML 路径")
    parser.add_argument("--novels_dir", type=str, required=True, help="txt 小说文件夹")
    parser.add_argument("--output_root", type=str, required=True, help="输出根目录")
    parser.add_argument("--run_py", type=str, default="run.py", help="MM_StoryAgent 的 run.py 路径")
    parser.add_argument("--mode", type=str, default="novel_path", choices=["novel_path", "inline"])
    parser.add_argument("--expected_success_count", type=int, default=None,
                        help="目标成功视频数；不填则默认要求全部 txt 都成功")
    parser.add_argument("--max_rounds", type=int, default=5, help="最大重跑轮数")
    parser.add_argument("--min_video_size_bytes", type=int, default=1024,
                        help="判定 output.mp4 成功的最小文件大小")
    args = parser.parse_args()

    template_config = Path(args.template_config).resolve()
    novels_dir = Path(args.novels_dir).resolve()
    output_root = Path(args.output_root).resolve()
    run_py = Path(args.run_py).resolve()

    if not template_config.exists():
        raise FileNotFoundError(f"模板 YAML 不存在: {template_config}")
    if not novels_dir.exists():
        raise FileNotFoundError(f"小说目录不存在: {novels_dir}")
    if not run_py.exists():
        raise FileNotFoundError(f"run.py 不存在: {run_py}")

    output_root.mkdir(parents=True, exist_ok=True)
    tmp_cfg_dir = output_root / "_generated_configs"
    tmp_cfg_dir.mkdir(parents=True, exist_ok=True)

    template_cfg = load_yaml(template_config)
    txt_files = sorted(novels_dir.glob("*.txt"))

    if not txt_files:
        print(f"[WARN] 在 {novels_dir} 下没有找到任何 txt 文件")
        return

    expected_success_count = args.expected_success_count
    if expected_success_count is None:
        expected_success_count = len(txt_files)

    if expected_success_count > len(txt_files):
        raise ValueError(
            f"expected_success_count={expected_success_count} 不能大于 txt 总数={len(txt_files)}"
        )

    print("=" * 80)
    print(f"总 txt 数量: {len(txt_files)}")
    print(f"目标成功数量: {expected_success_count}")
    print(f"最大重跑轮数: {args.max_rounds}")
    print("=" * 80)

    for round_idx in range(1, args.max_rounds + 1):
        success_files, failed_files = count_successes(txt_files, output_root)
        success_count = len(success_files)

        print("\n" + "=" * 80)
        print(f"[ROUND {round_idx}/{args.max_rounds}] 当前成功数量: {success_count}/{expected_success_count}")
        print("=" * 80)

        if success_count >= expected_success_count:
            print("[DONE] 已达到目标成功数量，停止重跑。")
            break

        if not failed_files:
            print("[DONE] 所有 txt 都已成功，停止重跑。")
            break

        need_count = expected_success_count - success_count
        print(f"[INFO] 本轮准备重跑失败任务数: {len(failed_files)}，还差 {need_count} 个成功")

        progress_this_round = 0

        for idx, novel_txt in enumerate(failed_files, start=1):
            # 如果已经达标，提前停止本轮
            success_files_now, _ = count_successes(txt_files, output_root)
            if len(success_files_now) >= expected_success_count:
                print("[DONE] 本轮中途已达到目标成功数量，停止本轮。")
                break

            print("-" * 80)
            print(f"[ROUND {round_idx}] retry {idx}/{len(failed_files)}: {novel_txt.name}")

            ok, story_dir = run_one(
                novel_txt=novel_txt,
                template_cfg=template_cfg,
                output_root=output_root,
                run_py=run_py,
                tmp_cfg_dir=tmp_cfg_dir,
                mode=args.mode,
            )

            if ok:
                print(f"[OK] success after retry: {novel_txt.name}")
                progress_this_round += 1
            else:
                print(f"[FAIL] still failed: {novel_txt.name}")

        success_files, failed_files = count_successes(txt_files, output_root)
        print("\n" + "=" * 80)
        print(f"[ROUND {round_idx}] 结束后成功数量: {len(success_files)}/{expected_success_count}")
        print(f"[ROUND {round_idx}] 本轮新增成功: {progress_this_round}")
        print("=" * 80)

        if len(success_files) >= expected_success_count:
            print("[DONE] 已达到目标成功数量，任务结束。")
            break

        if progress_this_round == 0:
            print("[WARN] 本轮没有新增成功任务，后续大概率继续失败。")
            # 你可以选择这里 break，也可以继续硬重试
            # 这里我保留继续尝试，直到 max_rounds
            continue

    # 最终统计
    success_files, failed_files = count_successes(txt_files, output_root)

    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print(f"成功数量: {len(success_files)}")
    print(f"失败数量: {len(failed_files)}")
    print("成功文件:")
    for x in success_files:
        print(f"  - {x.name}")
    print("失败文件:")
    for x in failed_files:
        print(f"  - {x.name}")
    print("=" * 80)

    if len(success_files) < expected_success_count:
        print("[WARN] 最终仍未达到目标成功数量。")


if __name__ == "__main__":
    main()