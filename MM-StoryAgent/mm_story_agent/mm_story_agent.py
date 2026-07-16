import time
import json
from pathlib import Path
import os
import traceback
import torch.multiprocessing as mp

mp.set_start_method("spawn", force=True)

from .base import init_tool_instance


def _run_modality_worker(modality, modality_cfg, pages, story_dir, return_dict):
    try:
        from mm_story_agent.base import init_tool_instance

        agent = init_tool_instance(modality_cfg)

        params = dict(modality_cfg.get("params", {}))
        params["pages"] = pages

        story_dir = Path(story_dir)
        save_path = story_dir / modality
        save_path.mkdir(parents=True, exist_ok=True)
        params["save_path"] = save_path

        result = agent.call(params)
        return_dict[modality] = {
            "ok": True,
            "result": result,
        }
    except Exception as e:
        return_dict[modality] = {
            "ok": False,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }


class MMStoryAgent:

    def __init__(self) -> None:
        # 这里按你当前实际想跑的模态来改
        # 全部跑：["image", "speech", "music", "sound"]
        # 常用稳妥版：["image", "music"]
        # 只复用旧图直接合成：[]
        self.modalities = ["image", "music"]

    def call_modality_agent(self, modality, agent, params, return_dict):
        result = agent.call(params)
        return_dict[modality] = result

    def _get_story_dir(self, config):
        if "story_dir" in config and config["story_dir"]:
            return Path(config["story_dir"])
        return Path(config["video_compose"]["params"]["story_dir"])

    def _get_pages_json_path(self, story_dir: Path):
        return story_dir / "pages.json"

    def _get_pages_txt_path(self, story_dir: Path):
        return story_dir / "pages.txt"

    def _save_pages(self, pages, story_dir: Path):
        story_dir.mkdir(parents=True, exist_ok=True)

        pages_json = self._get_pages_json_path(story_dir)
        pages_txt = self._get_pages_txt_path(story_dir)

        with open(pages_json, "w", encoding="utf-8") as f:
            json.dump(pages, f, ensure_ascii=False, indent=2)

        with open(pages_txt, "w", encoding="utf-8") as f:
            for idx, page in enumerate(pages, start=1):
                f.write(f"[PAGE {idx}]\n{page}\n\n")

    def _load_pages(self, story_dir: Path):
        pages_json = self._get_pages_json_path(story_dir)
        if not pages_json.exists():
            return None
        with open(pages_json, "r", encoding="utf-8") as f:
            return json.load(f)

    def write_story(self, config):
        cfg = config["story_writer"]
        story_writer = init_tool_instance(cfg)
        pages = story_writer.call(cfg["params"])
        return pages

    def _load_or_create_pages(self, config):
        story_dir = self._get_story_dir(config)
        story_dir.mkdir(parents=True, exist_ok=True)

        reuse_story = config.get("reuse_story", True)

        if reuse_story:
            old_pages = self._load_pages(story_dir)
            if old_pages is not None:
                print(f"[INFO] reuse existing pages from: {self._get_pages_json_path(story_dir)}")
                return old_pages

        print("[INFO] generating story pages ...")
        pages = self.write_story(config)
        self._save_pages(pages, story_dir)
        print(f"[INFO] pages saved to: {self._get_pages_json_path(story_dir)}")
        return pages

    def _expected_outputs_for_modality(self, modality, pages, story_dir: Path):
        if modality == "image":
            return [story_dir / "image" / f"p{i + 1}.png" for i in range(len(pages))]
        elif modality == "speech":
            return [story_dir / "speech" / f"p{i + 1}.wav" for i in range(len(pages))]
        elif modality == "sound":
            return [story_dir / "sound" / f"p{i + 1}.wav" for i in range(len(pages))]
        elif modality == "music":
            return [story_dir / "music" / "music.wav"]
        else:
            return []

    def _is_modality_complete(self, modality, pages, story_dir: Path):
        expected_files = self._expected_outputs_for_modality(modality, pages, story_dir)
        if not expected_files:
            return False
        return all(p.exists() for p in expected_files)

    def generate_modality_assets(self, config, pages):
        story_dir = self._get_story_dir(config)
        story_dir.mkdir(parents=True, exist_ok=True)

        skip_existing_assets = config.get("skip_existing_assets", True)

        ctx = mp.get_context("spawn")
        manager = ctx.Manager()
        return_dict = manager.dict()

        processes = []
        skipped_modalities = set()

        for modality in self.modalities:
            if skip_existing_assets and self._is_modality_complete(modality, pages, story_dir):
                print(f"[INFO] skip completed modality: {modality}")
                skipped_modalities.add(modality)
                continue

            modality_cfg = config[modality + "_generation"]

            p = ctx.Process(
                target=_run_modality_worker,
                args=(modality, modality_cfg, pages, story_dir, return_dict),
            )
            p.start()
            processes.append((modality, p))

        for modality, p in processes:
            p.join()
            if p.exitcode != 0 and modality not in return_dict:
                return_dict[modality] = {
                    "ok": False,
                    "error": f"Process for {modality} exited with code {p.exitcode}",
                    "traceback": "",
                }

        results = {}
        for modality in self.modalities:
            if modality in skipped_modalities:
                results[modality] = {
                    "modality": modality,
                    "skipped": True,
                }
                continue

            info = return_dict.get(modality, None)
            if info is None:
                raise RuntimeError(f"{modality} has no returned result.")

            if not info["ok"]:
                print(f"[ERROR] modality={modality}")
                print(info.get("traceback", ""))
                raise RuntimeError(f"{modality} failed: {info['error']}")

            results[modality] = info["result"]

        return results

    def compose_storytelling_video(self, config, pages):
        story_dir = self._get_story_dir(config)
        output_video = story_dir / "output.mp4"

        skip_existing_video = config.get("skip_existing_video", False)
        if skip_existing_video and output_video.exists():
            print(f"[INFO] skip video compose, existing file found: {output_video}")
            return

        video_compose_agent = init_tool_instance(config["video_compose"])
        params = config["video_compose"]["params"].copy()
        params["pages"] = pages
        video_compose_agent.call(params)

    def call(self, config):
        pages = self._load_or_create_pages(config)
        self.generate_modality_assets(config, pages)
        self.compose_storytelling_video(config, pages)