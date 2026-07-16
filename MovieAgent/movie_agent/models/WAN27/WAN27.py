import json
import os
from pathlib import Path
from typing import List, Dict, Any

from .wan_r2v_client import WanR2VClient


class WAN27_pipe:
    def __init__(self, args):
        self.args = args

        self.client = WanR2VClient(
            api_key=os.environ.get("DASHSCOPE_API_KEY"),
            model="wan2.7-r2v",
            resolution="1080P",
            watermark=False,
            prompt_extend=False,
            poll_interval=10,
            poll_timeout=1800,
            max_workers=4,
        )

        self.default_duration = 5
        self.default_seed = 12345
        self.default_negative_prompt = (
            "low quality, blurry, flickering, distorted body, "
            "bad anatomy, unstable camera, watermark, text artifacts, "
            "extra limbs, broken face, chaotic background"
        )

    def _normalize_prompt(self, prompt: str) -> str:
        if prompt is None or len(str(prompt).strip()) == 0:
            return "A cinematic realistic video"
        return str(prompt).strip()

    def _build_job(self, prompt: str, image_path: str, video_save_path: str) -> Dict[str, Any]:
        image_path = str(Path(image_path).resolve())
        video_save_path = str(Path(video_save_path).resolve())

        if not Path(image_path).exists():
            raise FileNotFoundError(f"WAN27 input image not found: {image_path}")

        Path(video_save_path).parent.mkdir(parents=True, exist_ok=True)

        prompt = self._normalize_prompt(prompt)

        return {
            "prompt": prompt,
            "save_path": video_save_path,
            "duration": self.default_duration,
            "reference_images": [image_path],
            "first_frame_url": image_path,
            "negative_prompt": self.default_negative_prompt,
            "seed": self.default_seed,
            "resolution": "1080P",
        }

    def predict(self, prompt, image_path, video_save_path, size=(1024, 512)):
        job = self._build_job(prompt, image_path, video_save_path)

        print("\n[MovieAgent -> WAN27] Running single request:")
        print(f"prompt={job['prompt']}")
        print(f"image_path={image_path}")
        print(f"video_save_path={video_save_path}")
        print("Use same image as reference_image and first_frame.\n")

        result = self.client.generate_single(**job)
        if result is None or not Path(video_save_path).exists():
            raise RuntimeError(f"WAN27 failed to generate video: {video_save_path}")

        return video_save_path

    def predict_batch(self, jobs: List[Dict[str, Any]]):
        if not jobs:
            print("[WAN27] No video jobs to run.")
            return {"success": [], "failed": []}

        api_jobs = []
        expected_outputs = []

        for job in jobs:
            prompt = job["prompt"]
            image_path = job["image_path"]
            video_save_path = job["video_save_path"]

            api_job = self._build_job(prompt, image_path, video_save_path)
            api_jobs.append(api_job)
            expected_outputs.append(video_save_path)

        print(f"\n[MovieAgent -> WAN27] Start batch video generation: {len(api_jobs)} jobs\n")
        records = self.client.batch_generate(api_jobs)

        success_outputs = []
        failed_outputs = []

        for record in records:
            save_path = record["save_path"]
            ok = Path(save_path).exists() and Path(save_path).stat().st_size > 1024
            if ok:
                success_outputs.append(save_path)
            else:
                failed_outputs.append({
                    "save_path": save_path,
                    "status": record.get("status"),
                    "error_code": record.get("error_code"),
                    "error_message": record.get("error_message"),
                })

        print(f"[WAN27] Success videos: {len(success_outputs)}")
        print(f"[WAN27] Failed videos : {len(failed_outputs)}")

        if failed_outputs:
            failed_json = Path(expected_outputs[0]).parent / "failed_video_jobs.json"
            with open(failed_json, "w", encoding="utf-8") as f:
                json.dump(failed_outputs, f, ensure_ascii=False, indent=2)
            print(f"[WAN27] Failed jobs saved to: {failed_json}")

        return {"success": success_outputs, "failed": failed_outputs}
