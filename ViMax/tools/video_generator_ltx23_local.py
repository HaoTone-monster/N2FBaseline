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
    """
    串行版 LTX 本地视频后端。

    关键修改：
    1. 增加类级别全局锁，保证同一时刻只跑一个 LTX 子进程。
    2. 增加可选的 CUDA 内存碎片缓解环境变量。
    3. 保持原来的接口不变，方便直接替换。
    """

    # 全局串行锁：所有实例共享
    _global_video_lock = asyncio.Lock()

    def __init__(
        self,
        ltx_python: str,
        ltx_workdir: str,
        checkpoint_path: str,
        distilled_lora_path: str,
        spatial_upscaler_path: str,
        gemma_root: str,
        pipeline_module: str = "ltx_pipelines.ti2vid_two_stages",
        cuda_visible_devices: str = "2,3",
        image_start_frame: int = 0,
        image_strength: float = 1.0,
        num_frames: int = 33,
        max_batch_size: int = 1,
        streaming_prefetch_count: int = 1,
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

        self.rate_limiter = rate_limiter

    def _run_ltx(self, prompt: str, image_path: str, output_path: str):
        prompt = (
        "High-quality 2D anime film style, consistent anime character design, "
        "clean line art, cel shading, stylized anime facial features, "
        "no photorealism, no live-action look, no realistic skin texture. "
        + prompt
        )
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
        ]

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = self.cuda_visible_devices

        # 缓解 PyTorch CUDA 内存碎片
        if "PYTORCH_CUDA_ALLOC_CONF" not in env:
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

        logging.info("[ViMax -> LTX23] Running command: %s", " ".join(cmd))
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

        # 当前适配器只使用第一张参考图
        if len(reference_image_paths) > 1:
            logging.warning(
                "LTX backend received %d reference images; only the first one will be used: %s",
                len(reference_image_paths),
                reference_image_paths[0],
            )

        image_path = str(Path(reference_image_paths[0]).resolve())

        if prompt is None or not str(prompt).strip():
            prompt = "A cinematic realistic video"

        tmp_dir = Path(".working_dir/ltx_cache")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        output_path = str((tmp_dir / f"{uuid.uuid4().hex}.mp4").resolve())

        # 串行化所有 LTX 视频生成任务
        async with self.__class__._global_video_lock:
            logging.info("[ViMax -> LTX23] Acquired global serial lock for video generation.")
            await asyncio.to_thread(
                self._run_ltx,
                prompt,
                image_path,
                output_path,
            )

        with open(output_path, "rb") as f:
            video_bytes = f.read()

        return VideoOutput(fmt="bytes", ext="mp4", data=video_bytes)