from pathlib import Path
import os
import subprocess
from pathlib import Path

class LTX23_pipe:
    def __init__(self, args):
        self.args = args

        # 这里改成“你单独跑通 LTX 命令时所在环境”的 python 路径
        # 在那个环境里执行 which python，把结果填到这里
        self.ltx_python = "/home/dancer/pro/novel2film/LTX-2/.venv/bin/python"

        # 这里改成 LTX-2 仓库目录
        self.ltx_workdir = "/home/dancer/pro/novel2film/LTX-2"

        # 你已经验证跑通的模型路径
        self.checkpoint_path = "/home/dancer/pro/novel2film/MovieAgent-main/movie_agent/weight/LTX2.3/ltx-2.3-22b-dev.safetensors"
        self.distilled_lora_path = "/home/dancer/pro/novel2film/MovieAgent-main/movie_agent/weight/LTX2.3/ltx-2.3-22b-distilled-lora-384.safetensors"
        self.spatial_upscaler_path = "/home/dancer/pro/novel2film/MovieAgent-main/movie_agent/weight/LTX2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors"
        self.gemma_root = "/home/dancer/pro/novel2film/MovieAgent-main/movie_agent/weight/Gamma3"

        # 让 LTX subprocess 跑在另一张卡上，避免和 MovieAgent 主进程抢卡
        # 你可以改成 "1" / "2" / "3"
        self.ltx_cuda_visible_devices = "1,2,3"

        # 你已经跑通的是 two_stages
        self.pipeline_module = "ltx_pipelines.ti2vid_two_stages"

        # 这些参数照你跑通的命令来
        self.image_start_frame = "0"
        self.image_strength = "1.0"
        self.num_frames = "33"
        self.max_batch_size = "1"
        self.streaming_prefetch_count = "1"

    def predict(self, prompt, image_path, video_save_path, size=(576, 320)):

        image_path = str(Path(image_path).resolve())
        video_save_path = str(Path(video_save_path).resolve())

        # prompt 兜底
        if prompt is None or len(str(prompt).strip()) == 0:
            prompt = "A cinematic realistic video"

        # 确保输出目录存在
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

        print("\n[MovieAgent -> LTX23] Running command:")
        print(" ".join(cmd))
        print(f"[MovieAgent -> LTX23] CUDA_VISIBLE_DEVICES={self.ltx_cuda_visible_devices}\n")

        subprocess.run(
            cmd,
            cwd=self.ltx_workdir,
            env=env,
            check=True,
        )

        if not Path(video_save_path).exists():
            raise FileNotFoundError(f"LTX output video not found: {video_save_path}")