import os
from typing import Dict, List

from gemini_client import GeminiClient


class GeminiImage_pipe:
    """
    用 Gemini 原生图片模型替换 ROICtrl 的首帧生成。

    特点：
    1. 真正会读取 refer_images 作为参考图。
    2. 接口保持和 ROICtrl_pipe.predict(...) 一致，方便直接接入 tools.py。
    3. 不支持 ROICtrl 那种精确 ROI 框控制；character_box 只用于辅助生成文字布局提示。
    """

    def __init__(self, args, device="cuda"):
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("未找到 GEMINI_API_KEY 或 GOOGLE_API_KEY")

        # 默认用 Nano Banana，也就是 gemini-2.5-flash-image
        # 你也可以在命令行里额外传 args.gemini_image_model
        self.model_name = getattr(args, "gemini_image_model", None) or "gemini-3.1-flash-image-preview"
        self.client = GeminiClient(api_key=api_key, model=self.model_name)

    def _layout_hint(self, character_box) -> str:
        if not character_box:
            return ""

        if isinstance(character_box, dict):
            desc = []
            for name, box in character_box.items():
                try:
                    x1, y1, x2, y2 = box
                    cx = (x1 + x2) / 2.0
                    if cx < 0.33:
                        pos = "left"
                    elif cx > 0.66:
                        pos = "right"
                    else:
                        pos = "center"
                    desc.append("%s at the %s side of the frame" % (name, pos))
                except Exception:
                    desc.append(str(name))
            return "Character layout hint: %s." % "; ".join(desc)

        if isinstance(character_box, list):
            return "Characters that should appear: %s." % ", ".join([str(x) for x in character_box])

        return ""

    def _reference_hint(self, refer_images, character_box) -> str:
        if not refer_images:
            return ""

        if isinstance(character_box, list) and len(character_box) == len(refer_images):
            pairs = []
            for idx, name in enumerate(character_box):
                pairs.append("reference image %d corresponds to %s" % (idx + 1, name))
            return "Use the provided character reference images carefully: %s." % "; ".join(pairs)

        return "Use the provided images as strict character identity references and preserve facial identity, hairstyle, clothing style, and overall appearance as much as possible."

    def predict(self, prompt, refer_images, character_box, save_name, size, seed=0):
        width, height = size

        system_instruction = (
            "You are generating a cinematic first-frame image for a movie shot. "
            "When reference images are provided, preserve the identity of the referenced characters as much as possible. "
            "Return an image only."
        )

        final_prompt = (
            "Generate a cinematic movie still / first frame. "
            "Follow this shot description: %s\n\n"
            "%s\n"
            "%s\n"
            "Image requirements: high quality, coherent composition, natural anatomy, consistent faces, movie lighting. "
            "Aspect ratio target: %dx%d."
        ) % (
            prompt,
            self._reference_hint(refer_images, character_box),
            self._layout_hint(character_box),
            width,
            height,
        )

        valid_refs = []
        for img in (refer_images or []):
            if img and os.path.exists(img):
                valid_refs.append(img)

        self.client.save_first_image(
            prompt=final_prompt,
            save_path=save_name,
            model=self.model_name,
            input_images=valid_refs,
            system_instruction=system_instruction,
            temperature=0.7,
            top_p=0.95,
        )
