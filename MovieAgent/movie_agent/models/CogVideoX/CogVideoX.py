from PIL import Image
import torch
from diffusers import CogVideoXImageToVideoPipeline
from diffusers.utils import export_to_video
import cv2


class CogVideoX_pipe:
    def __init__(self):
        self.SAMPLE_RATE = 24000

        # 关键：使用 device_map，而不是 enable_model_cpu_offload()
        self.pipe = CogVideoXImageToVideoPipeline.from_pretrained(
            "/home/dancer/pro/novel2film/MovieAgent-main/movie_agent/weight/Cogvideox",
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            device_map="balanced",   # 或 "auto"
            max_memory={
                0: "22GiB",
                1: "220GiB",
                2: "22GiB",
                3: "22GiB",
                "cpu": "88GiB"
            }
        )

        # 可选优化
        # 注意：多卡拆分时，不要再 enable_model_cpu_offload()
        # self.pipe.vae.enable_tiling()
        # self.pipe.vae.enable_slicing()

    def predict(self, prompt, image_path, video_save_path, size):
        video_reader = cv2.VideoCapture(image_path)
        success, frame = video_reader.read()
        video_reader.release()

        if not success:
            raise ValueError(f"无法从 {image_path} 读取首帧")

        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), "RGB")
        image = image.resize(size)

        # generator 最好放到主卡
        generator = torch.Generator(device="cuda:0").manual_seed(42)

        result = self.pipe(
            prompt=prompt,
            image=image,
            num_videos_per_prompt=1,
            num_inference_steps=50,
            num_frames=49,
            guidance_scale=6,
            generator=generator,
        )

        video_frames = result.frames[0]
        export_to_video(video_frames, video_save_path, fps=8)