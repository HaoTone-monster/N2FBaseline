import os
import subprocess
from pathlib import Path


class LTX23_pipe:
    def __init__(self, args):
        self.args = args
        self.ltx_python = getattr(args, "ltx_python", "/home/dancer/pro/novel2film/LTX-2/.venv/bin/python")
        self.ltx_workdir = getattr(args, "ltx_workdir", "/home/dancer/pro/novel2film/LTX-2")
        self.checkpoint_path = getattr(args, "ltx_checkpoint_path", "/home/dancer/pro/novel2film/MovieAgent-main/movie_agent/weight/LTX2.3/ltx-2.3-22b-dev.safetensors")
        self.distilled_lora_path = getattr(args, "ltx_distilled_lora_path", "/home/dancer/pro/novel2film/MovieAgent-main/movie_agent/weight/LTX2.3/ltx-2.3-22b-distilled-lora-384.safetensors")
        self.spatial_upscaler_path = getattr(args, "ltx_spatial_upscaler_path", "/home/dancer/pro/novel2film/MovieAgent-main/movie_agent/weight/LTX2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors")
        self.gemma_root = getattr(args, "ltx_gemma_root", "/home/dancer/pro/novel2film/MovieAgent-main/movie_agent/weight/Gamma3")
        self.ltx_cuda_visible_devices = getattr(args, "ltx_cuda_visible_devices", "0,1")
        self.pipeline_module = getattr(args, "ltx_pipeline_module", "ltx_pipelines.ti2vid_two_stages")
        self.image_start_frame = str(getattr(args, "ltx_image_start_frame", "0"))
        self.image_strength = str(getattr(args, "ltx_image_strength", "1.0"))
        self.num_frames = str(getattr(args, "ltx_num_frames", "33"))
        self.max_batch_size = str(getattr(args, "ltx_max_batch_size", "1"))
        self.streaming_prefetch_count = str(getattr(args, "ltx_streaming_prefetch_count", "1"))

    def predict(self, prompt, image_path, video_save_path, size=(1024, 576)):
        image_path = str(Path(image_path).resolve())
        video_save_path = str(Path(video_save_path).resolve())

        if prompt is None or len(str(prompt).strip()) == 0:
            prompt = "A cinematic realistic video."
        prompt = str(prompt).replace("\n", " ").strip()

        Path(video_save_path).parent.mkdir(parents=True, exist_ok=True)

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
            "--output-path", video_save_path,
        ]

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = self.ltx_cuda_visible_devices

        print("\n[LTX23] Running command:")
        print(" ".join(cmd))
        print(f"[LTX23] CUDA_VISIBLE_DEVICES={self.ltx_cuda_visible_devices}\n")

        subprocess.run(cmd, cwd=self.ltx_workdir, env=env, check=True)

        if not Path(video_save_path).exists():
            raise FileNotFoundError(f"LTX output video not found: {video_save_path}")

        return video_save_path