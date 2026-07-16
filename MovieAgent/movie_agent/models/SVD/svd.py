from PIL import Image
import torch
from diffusers import StableVideoDiffusionPipeline
from diffusers.utils import load_image, export_to_video
from pathlib import Path


class SVD_pipe:
    def __init__(self, args):
        # 本地 SVD 权重目录
        model_path = Path("/home/dancer/pro/novel2film/MovieAgent-main/movie_agent/weight/SVD")

        if not model_path.exists():
            raise ValueError(f"SVD model path does not exist: {model_path}")

        self.pipe = StableVideoDiffusionPipeline.from_pretrained(
            str(model_path),
            torch_dtype=torch.float16,
            variant="fp16",
            local_files_only=True,
        )

        # 24G 卡建议开这个，省显存
        self.pipe.enable_model_cpu_offload()

        # 如果后面你显存还够，也可以试这个进一步省一点
        # self.pipe.unet.enable_forward_chunking()

        self.args = args

    def predict(self, prompt, image_path, video_save_path, size=(576, 320)):
        """
        prompt: 这里 SVD 基本不太用 prompt，保留接口兼容
        image_path: 输入图片路径
        video_save_path: 输出 mp4 路径
        size: (width, height)
        """

        # 直接读取输入图片
        image = load_image(image_path)
        image = image.convert("RGB")
        image = image.resize(size)

        generator = torch.manual_seed(42)

        # num_frames 可以先保守一点，减少显存占用
        result = self.pipe(
            image,
            decode_chunk_size=4,
            generator=generator,
            num_frames=14,
        )

        frames = result.frames[0]
        frames = [frame.resize(size) for frame in frames]

        export_to_video(frames, video_save_path, fps=7)