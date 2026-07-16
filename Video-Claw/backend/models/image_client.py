# -*- coding: utf-8 -*-
"""
Unified image generation client for AIGC-Claw / Video-Claw.

This version is aligned with your backend/config.yaml:

models:
  image_t2i: "gemini-3.1-flash-image-preview"
  image_it2i: "gemini-3.1-flash-image-preview"

重要说明：
- 不再在启动时导入 DashScopeClient / SeedreamClient / ImageGPT。
- 图片生成默认全部走 GeminiImageClient。
- 如果前端残留选择了 api/dashscope/wan2.7-image，也会 fallback 到 Gemini，避免
  name 'DashScopeClient' is not defined。
"""

from __future__ import annotations

import os
import re
import logging
from pathlib import Path
from typing import Any, List, Optional

try:
    from config import Config
except Exception:
    Config = None  # type: ignore

try:
    from models.image_gemini31 import GeminiImageClient
except ImportError:
    from image_gemini31 import GeminiImageClient  # type: ignore


logger = logging.getLogger(__name__)


class ImageClient:
    """
    Unified Image Generation Client.

    当前版本：
    - Gemini image model: 正常路由
    - 其他 image model: fallback 到 Gemini image model
    """

    def __init__(
        self,
        dashscope_api_key: Optional[str] = None,
        dashscope_base_url: Optional[str] = None,
        gpt_api_key: Optional[str] = None,
        gpt_base_url: Optional[str] = None,
        proxy: Optional[str] = None,
        ark_api_key: Optional[str] = None,
        ark_base_url: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        gemini_base_url: Optional[str] = None,
    ):
        self.base_save_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "code",
            "result",
            "image_client",
        )

        # 尽量兼容不同版本的 GeminiImageClient 构造函数。
        self.gemini_client = self._build_gemini_client(
            api_key=gemini_api_key,
            base_url=gemini_base_url,
            proxy=proxy,
        )

    def _build_gemini_client(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        proxy: Optional[str] = None,
    ):
        """
        兼容多种 GeminiImageClient 构造方式：
        - GeminiImageClient()
        - GeminiImageClient(api_key=..., base_url=...)
        - GeminiImageClient(api_key=..., base_url=..., proxy=...)
        """
        candidates = []

        if api_key or base_url or proxy:
            candidates.append(
                {
                    "api_key": api_key,
                    "base_url": base_url,
                    "proxy": proxy,
                }
            )
            candidates.append(
                {
                    "api_key": api_key,
                    "base_url": base_url,
                }
            )

        candidates.append({})

        last_error = None
        for kwargs in candidates:
            clean_kwargs = {k: v for k, v in kwargs.items() if v is not None}
            try:
                return GeminiImageClient(**clean_kwargs)
            except TypeError as e:
                last_error = e
                continue

        raise RuntimeError(f"Failed to initialize GeminiImageClient: {last_error}")

    def generate_image(
        self,
        prompt: str,
        image_paths: Optional[List[str]] = None,
        model: str = "gemini-3.1-flash-image-preview",
        save_dir: Optional[str] = None,
        session_id: Optional[str] = None,
        video_ratio: Optional[str] = "16:9",
        resolution: Optional[str] = "2K",
    ) -> List[str]:
        """
        Generate image(s).

        Args:
            prompt: 文本提示词
            image_paths: 参考图路径列表，可为空
            model: 模型名。即使传入 wan2.7-image，也会 fallback 到 Gemini
            save_dir: 输出目录
            session_id: session id
            video_ratio: 16:9 / 9:16 / 1:1 / 4:3 / 3:4
            resolution: 720P / 1080P / 2K / 4K / 1024*1024

        Returns:
            List[str]: 本地图片路径列表
        """
        if not model:
            model = "gemini-3.1-flash-image-preview"

        original_model = model
        model_lower = model.lower()

        if "gemini" not in model_lower:
            logger.warning(
                "ImageClient received non-Gemini image model=%s, "
                "but current backend is configured for Gemini image. "
                "Fallback to gemini-3.1-flash-image-preview.",
                model,
            )
            model = "gemini-3.1-flash-image-preview"

        size = self._resolve_size(video_ratio=video_ratio, resolution=resolution)

        if not save_dir:
            if session_id:
                save_dir = os.path.join(self.base_save_dir, session_id)
            else:
                save_dir = self.base_save_dir

        os.makedirs(save_dir, exist_ok=True)

        self._log_request(
            prompt=prompt,
            image_paths=image_paths,
            original_model=original_model,
            resolved_model=model,
            video_ratio=video_ratio,
            resolution=resolution,
            size=size,
            save_dir=save_dir,
            session_id=session_id,
        )

        paths = self._call_gemini_generate_image(
            prompt=prompt,
            image_paths=image_paths,
            model=model,
            save_dir=save_dir,
            session_id=session_id,
            video_ratio=video_ratio,
            resolution=resolution,
            size=size,
        )

        paths = self._normalize_paths(paths)

        valid_paths = []
        for p in paths:
            if isinstance(p, str) and os.path.exists(p) and os.path.getsize(p) > 0:
                valid_paths.append(os.path.abspath(p))
            elif isinstance(p, str):
                # 有些客户端可能返回 URL 或刚下载前的路径，这里先保留，避免误杀。
                valid_paths.append(p)

        if not valid_paths:
            raise RuntimeError(
                f"Gemini image generation returned no valid image. "
                f"model={model}, save_dir={save_dir}"
            )

        return valid_paths

    def _call_gemini_generate_image(
        self,
        prompt: str,
        image_paths: Optional[List[str]],
        model: str,
        save_dir: str,
        session_id: Optional[str],
        video_ratio: Optional[str],
        resolution: Optional[str],
        size: str,
    ) -> Any:
        """
        兼容不同版本 image_gemini31.py 里的 generate_image 参数签名。

        会按从完整到简单的顺序尝试调用。
        """
        client = self.gemini_client

        if not hasattr(client, "generate_image"):
            raise RuntimeError(
                "GeminiImageClient has no generate_image method. "
                "Please check backend/models/image_gemini31.py"
            )

        call_candidates = [
            {
                "prompt": prompt,
                "image_paths": image_paths,
                "model": model,
                "save_dir": save_dir,
                "session_id": session_id,
                "video_ratio": video_ratio,
                "resolution": resolution,
                "size": size,
            },
            {
                "prompt": prompt,
                "image_paths": image_paths,
                "model": model,
                "save_dir": save_dir,
                "session_id": session_id,
                "size": size,
            },
            {
                "prompt": prompt,
                "image_paths": image_paths,
                "model": model,
                "save_dir": save_dir,
                "size": size,
            },
            {
                "prompt": prompt,
                "image_paths": image_paths,
                "model": model,
                "save_dir": save_dir,
            },
            {
                "prompt": prompt,
                "image_paths": image_paths,
                "save_dir": save_dir,
            },
            {
                "prompt": prompt,
                "save_dir": save_dir,
            },
            {
                "prompt": prompt,
            },
        ]

        last_error = None
        for kwargs in call_candidates:
            clean_kwargs = {k: v for k, v in kwargs.items() if v is not None}
            try:
                return client.generate_image(**clean_kwargs)
            except TypeError as e:
                last_error = e
                continue

        raise RuntimeError(f"Failed to call GeminiImageClient.generate_image: {last_error}")

    def _resolve_size(
        self,
        video_ratio: Optional[str] = "16:9",
        resolution: Optional[str] = "2K",
    ) -> str:
        size_map = {
            "16:9": {
                "720P": "1280*720",
                "1080P": "1920*1080",
                "2K": "2560*1440",
                "4K": "3840*2160",
            },
            "9:16": {
                "720P": "720*1280",
                "1080P": "1080*1920",
                "2K": "1440*2560",
                "4K": "2160*3840",
            },
            "4:3": {
                "720P": "960*720",
                "1080P": "1440*1080",
                "2K": "2560*1920",
                "4K": "3840*2880",
            },
            "3:4": {
                "720P": "720*960",
                "1080P": "1080*1440",
                "2K": "1920*2560",
                "4K": "2880*3840",
            },
            "1:1": {
                "720P": "720*720",
                "1080P": "1080*1080",
                "2K": "2560*2560",
                "4K": "3840*3840",
            },
        }

        if isinstance(resolution, str) and re.match(r"^\d+[x*]\d+$", resolution):
            return resolution.replace("x", "*")

        ratio = video_ratio or "16:9"
        res = resolution or "1080P"

        return size_map.get(ratio, size_map["16:9"]).get(res, "1920*1080")

    def _normalize_paths(self, result: Any) -> List[str]:
        if result is None:
            return []

        if isinstance(result, str):
            return [result]

        if isinstance(result, Path):
            return [str(result)]

        if isinstance(result, list):
            normalized = []
            for item in result:
                if isinstance(item, str):
                    normalized.append(item)
                elif isinstance(item, Path):
                    normalized.append(str(item))
                elif isinstance(item, dict):
                    for key in ("path", "file_path", "local_path", "image_path", "url"):
                        if item.get(key):
                            normalized.append(str(item[key]))
                            break
            return normalized

        if isinstance(result, dict):
            for key in ("paths", "images", "result", "outputs"):
                value = result.get(key)
                if value:
                    return self._normalize_paths(value)

            for key in ("path", "file_path", "local_path", "image_path", "url"):
                if result.get(key):
                    return [str(result[key])]

        return []

    def _log_request(
        self,
        prompt: str,
        image_paths: Optional[List[str]],
        original_model: str,
        resolved_model: str,
        video_ratio: Optional[str],
        resolution: Optional[str],
        size: str,
        save_dir: str,
        session_id: Optional[str],
    ) -> None:
        print_model_input = False

        try:
            print_model_input = bool(getattr(Config, "PRINT_MODEL_INPUT", False))
        except Exception:
            print_model_input = False

        if not print_model_input:
            logger.info(
                "ImageClient routed to Gemini: original_model=%s resolved_model=%s "
                "refs=%d ratio=%s resolution=%s size=%s save_dir=%s",
                original_model,
                resolved_model,
                len(image_paths or []),
                video_ratio,
                resolution,
                size,
                save_dir,
            )
            return

        lines = [
            "---- IMAGE GENERATION REQUEST ----",
            f"Prompt: {prompt}",
            f"Original Model: {original_model}",
            f"Resolved Model: {resolved_model}",
            f"Video Ratio: {video_ratio}",
            f"Resolution: {resolution}",
            f"Final Size: {size}",
            f"Save Dir: {save_dir}",
        ]

        if session_id:
            lines.append(f"Session ID: {session_id}")

        if image_paths:
            lines.append(f"Refs: {len(image_paths)}")
            for p in image_paths:
                lines.append(" - [Base64图片]" if str(p).startswith("data:") else f" - {p}")

        lines.append("-" * 30)
        logger.info("\n%s", "\n".join(lines))