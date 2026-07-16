import os
from typing import Dict, List, Optional

from .gemini_client import GeminiClient


class GeminiImage_pipe:
    """
    用 Gemini 原生图片模型替换 MM_StoryAgent / ROICtrl 风格的首帧生成。

    设计目标：
    1. 真正读取 refer_images 作为参考图。
    2. 接口尽量保持简单，方便接到 agent 里。
    3. 不依赖 diffusers，不触发 SDXL / transformers 的版本链。
    4. character_box 只做文字布局提示，不做精确 ROI 控制。
    """

    def __init__(self, args=None, device="cuda"):
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("未找到 GEMINI_API_KEY 或 GOOGLE_API_KEY")

        self.device = device
        self.model_name = (
            getattr(args, "gemini_image_model", None)
            if args is not None else None
        ) or "gemini-3.1-flash-image-preview"

        self.client = GeminiClient(
            api_key=api_key,
            model=self.model_name,
        )

    def _normalize_box_dict(self, character_box) -> Dict[str, List[float]]:
        """
        支持：
        1. {"Alice": [x1,y1,x2,y2], ...}
        2. 其他情况直接忽略
        """
        if isinstance(character_box, dict):
            return character_box
        return {}

    def _layout_hint(self, character_box) -> str:
        """
        把 character_box 转成软提示，不做硬约束。
        """
        if not character_box:
            return ""

        if isinstance(character_box, dict):
            desc = []
            for name, box in character_box.items():
                try:
                    x1, y1, x2, y2 = box
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0

                    if cx < 0.33:
                        horiz = "left"
                    elif cx > 0.66:
                        horiz = "right"
                    else:
                        horiz = "center"

                    if cy < 0.33:
                        vert = "upper"
                    elif cy > 0.66:
                        vert = "lower"
                    else:
                        vert = "middle"

                    desc.append(f"{name} near the {vert}-{horiz} area of the frame")
                except Exception:
                    desc.append(str(name))

            if desc:
                return "Character layout hint: " + "; ".join(desc) + "."

        if isinstance(character_box, list):
            try:
                return "Characters that should appear: %s." % ", ".join([str(x) for x in character_box])
            except Exception:
                return ""

        return ""

    def _reference_hint(self, refer_images, character_box) -> str:
        """
        告诉模型这些图是身份参考图。
        """
        if not refer_images:
            return ""

        if isinstance(character_box, list) and len(character_box) == len(refer_images):
            pairs = []
            for idx, name in enumerate(character_box):
                pairs.append("reference image %d corresponds to %s" % (idx + 1, name))
            return (
                "Use the provided character reference images carefully: %s. "
                "Preserve facial identity, hairstyle, clothing style, and overall appearance."
                % "; ".join(pairs)
            )

        if isinstance(character_box, dict):
            names = list(character_box.keys())
            if len(names) == len(refer_images):
                pairs = []
                for idx, name in enumerate(names):
                    pairs.append("reference image %d corresponds to %s" % (idx + 1, name))
                return (
                    "Use the provided character reference images carefully: %s. "
                    "Preserve facial identity, hairstyle, clothing style, and overall appearance."
                    % "; ".join(pairs)
                )

        return (
            "Use the provided images as strict character identity references. "
            "Preserve facial identity, hairstyle, clothing style, and overall appearance as much as possible."
        )

    def _style_hint(self) -> str:
        return (
            "Image requirements: high quality, coherent composition, natural anatomy, "
            "consistent faces, cinematic framing, movie lighting, visually clean details."
        )

    def _build_prompt(
        self,
        prompt: str,
        refer_images: Optional[List[str]],
        character_box,
        width: int,
        height: int,
    ) -> str:
        reference_hint = self._reference_hint(refer_images, character_box)
        layout_hint = self._layout_hint(character_box)

        final_prompt = (
            "Generate a cinematic movie still / first frame.\n"
            "Follow this shot description:\n"
            f"{prompt}\n\n"
            f"{reference_hint}\n"
            f"{layout_hint}\n"
            f"{self._style_hint()}\n"
            f"Aspect ratio target: {width}x{height}.\n"
            "Return only the image."
        )
        return final_prompt.strip()

    def _filter_valid_refs(self, refer_images: Optional[List[str]]) -> List[str]:
        valid_refs = []
        for img in (refer_images or []):
            if img and os.path.exists(img):
                valid_refs.append(img)
        return valid_refs

    def predict(
        self,
        prompt: str,
        refer_images: Optional[List[str]],
        character_box,
        save_name: str,
        size,
        seed: int = 0,
    ):
        """
        为了兼容你之前的调用风格，保留 predict(...) 接口。

        参数：
        - prompt: 当前镜头/页面描述
        - refer_images: 参考图路径列表
        - character_box: 角色信息或布局提示
        - save_name: 输出图片路径
        - size: (width, height)
        - seed: 目前仅保留参数位；你的 GeminiClient 接口里暂未真正传 seed
        """
        width, height = size

        system_instruction = (
            "You are generating a cinematic first-frame image for a movie shot. "
            "When reference images are provided, preserve the identity of the referenced characters as much as possible. "
            "Keep the scene visually coherent and cinematic. "
            "Return an image only."
        )

        valid_refs = self._filter_valid_refs(refer_images)
        final_prompt = self._build_prompt(
            prompt=prompt,
            refer_images=valid_refs,
            character_box=character_box,
            width=width,
            height=height,
        )

        # 直接复用你上传的 GeminiClient.save_first_image()
        self.client.save_first_image(
            prompt=final_prompt,
            save_path=save_name,
            model=self.model_name,
            input_images=valid_refs,
            system_instruction=system_instruction,
            temperature=0.7,
            top_p=0.95,
        )

        return final_prompt, save_name