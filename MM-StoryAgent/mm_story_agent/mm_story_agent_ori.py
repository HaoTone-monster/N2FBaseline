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
        # self.modalities = ["image", "speech","music", "sound"]
        self.modalities = ["image","music"]

    def call_modality_agent(self, modality, agent, params, return_dict):
        result = agent.call(params)
        return_dict[modality] = result

    def write_story(self, config):
        cfg = config["story_writer"]
        story_writer = init_tool_instance(cfg)
        pages = story_writer.call(cfg["params"])
        return pages
    
    def generate_modality_assets(self, config, pages):
        if "story_dir" in config:
            story_dir = config["story_dir"]
        else:
            story_dir = config["video_compose"]["params"]["story_dir"]

        os.makedirs(story_dir, exist_ok=True)

        ctx = mp.get_context("spawn")
        manager = ctx.Manager()
        return_dict = manager.dict()

        processes = []

        for modality in self.modalities:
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
        video_compose_agent = init_tool_instance(config["video_compose"])
        params = config["video_compose"]["params"].copy()
        params["pages"] = pages
        video_compose_agent.call(params)

    def call(self, config):
        pages = self.write_story(config)
        images = self.generate_modality_assets(config, pages)
        self.compose_storytelling_video(config, pages)
