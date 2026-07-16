import os
import uuid
import asyncio
import logging
import subprocess
from pathlib import Path
from typing import List, Optional

from interfaces.video_output import VideoOutput
from utils.rate_limiter import RateLimiter


class VideoGeneratorLTX23Local:
    def __init__(
        self,
        ltx_python: str,
        ltx_workdir: str,
        checkpoint_path: str,
        distilled_lora_path: str,
        spatial_upscaler_path: str,
        gemma_root: str,
        pipeline_module: str = "ltx_pipelines.ti2vid_two_stages",
        cuda_visible_devices: str = "1,2,3",
        image_start_frame: int = 0,
        image_strength: float = 1.0,
        num_frames: int = 33,
        max_batch_size: int = 1,
        streaming_prefetch_count: int = 1,
        width: int = 576,
        height: int = 320,
        rate_limiter: Optional[RateLimiter] = None,
    ):
        self.ltx_python = ltx_python
        self.ltx_workdir = ltx_workdir
        self.checkpoint_path = checkpoint_path
        self.distilled_lora_path = distilled_lora_path
        self.spatial_upscaler_path = spatial_upscaler_path
        self.gemma_root = gemma_root
        self.pipeline_module = pipeline_module
        self.cuda_visible_devices = cuda_visible_devices

        self.image_start_frame = str(image_start_frame)
        self.image_strength = str(image_strength)
        self.num_frames = str(num_frames)
        self.max_batch_size = str(max_batch_size)
        self.streaming_prefetch_count = str(streaming_prefetch_count)

        self.width = int(width)
        self.height = int(height)
        self.rate_limiter = rate_limiter

    def _run_ltx(self, prompt: str, image_path: str, output_path: str):
        cmd = [
            self.ltx_python,
            "-m",
            self.pipeline_module,
            "--checkpoint-path", self.checkpoint_path,
            "--distilled-lora", self.distilled_lora_path, "0.8",
            "--image", image_path, self.image_start_frame, self.image_strength, self.num_frames,
            "--spatial-upsampler-path", self.spatial_upscaler_path,
            "--gemma-root", self.gemma_root,
            "--prompt", prompt,
            "--max-batch-size", self.max_batch_size,
            "--streaming-prefetch-count", self.streaming_prefetch_count,
            "--output-path", output_path,
            "--width", str(self.width),
            "--height", str(self.height),
        ]

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = self.cuda_visible_devices

        logging.info("[ViMax -> LTX23] %s", " ".join(cmd))
        logging.info("[ViMax -> LTX23] CUDA_VISIBLE_DEVICES=%s", self.cuda_visible_devices)

        subprocess.run(
            cmd,
            cwd=self.ltx_workdir,
            env=env,
            check=True,
        )

        if not Path(output_path).exists():
            raise FileNotFoundError(f"LTX output video not found: {output_path}")

    async def generate_single_video(
        self,
        prompt: str,
        reference_image_paths: List[str],
        **kwargs,
    ) -> VideoOutput:
        if self.rate_limiter:
            await self.rate_limiter.acquire()

        if not reference_image_paths:
            raise ValueError("LTX local backend requires at least one reference image.")

        # ViMax 现有 shot 生成里 medium/large shot 可能会传 [first_frame, last_frame]
        # 你当前 LTX 接法只支持一个 image，这里先取第一张
        if len(reference_image_paths) > 1:
            logging.warning(
                "LTX local backend received %d reference images; "
                "current adapter only uses the first one: %s",
                len(reference_image_paths),
                reference_image_paths[0],
            )

        image_path = str(Path(reference_image_paths[0]).resolve())

        if prompt is None or not str(prompt).strip():
            prompt = "A cinematic realistic video"

        tmp_dir = Path(".working_dir/ltx_cache")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        output_path = str((tmp_dir / f"{uuid.uuid4().hex}.mp4").resolve())

        await asyncio.to_thread(
            self._run_ltx,
            prompt,
            image_path,
            output_path,
        )

        with open(output_path, "rb") as f:
            video_bytes = f.read()

        return VideoOutput(fmt="bytes", ext="mp4", data=video_bytes)