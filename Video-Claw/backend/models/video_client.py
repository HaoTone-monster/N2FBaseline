# -*- coding: utf-8 -*-
"""
统一视频生成客户端：VideoClient

适配目标：
- 默认视频模型：wan2.7-r2v
- Wan2.7-R2V 使用 direct client: models.video_wan27_r2v.Wan27R2VClient
- 将前面 Gemini 生成出来的图片同时作为：
    1) reference_image
    2) first_frame
- DashScope / Kling / Seedance 不在启动时强制 import，只有真正选到时才懒加载。
  这样即使项目里缺少 video_dashscope.py / video_kling.py / video_seedance.py，
  也不会影响你当前 wan2.7-r2v 工作流启动。

保持原项目调用接口不变：
    VideoClient(...).generate_video(...)
"""

from __future__ import annotations

import os
import sys
import logging
from typing import Any, Optional


models_dir = os.path.dirname(os.path.abspath(__file__))
backend_dir = os.path.dirname(models_dir)
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

try:
    from config import Config
except Exception:  # 便于单文件语法测试
    Config = None  # type: ignore

try:
    from models.video_wan27_r2v import Wan27R2VClient
except ImportError:
    from video_wan27_r2v import Wan27R2VClient  # type: ignore


logger = logging.getLogger(__name__)


class VideoClient:
    def __init__(
        self,
        dashscope_api_key: Optional[str] = None,
        dashscope_base_url: Optional[str] = None,
        kling_access_key: Optional[str] = None,
        kling_secret_key: Optional[str] = None,
        kling_base_url: Optional[str] = None,
        ark_api_key: Optional[str] = None,
        ark_base_url: Optional[str] = None,
    ):
        """
        Unified Video Generation Client.

        当前默认只初始化 Wan27R2VClient，其他客户端全部懒加载。
        这样可以避免：
            NameError: name 'DashScopeClient' is not defined
            ModuleNotFoundError: No module named 'models.video_dashscope'
            ModuleNotFoundError: No module named 'models.video_kling'
        """

        self.dashscope_api_key = dashscope_api_key or self._config_value("DASHSCOPE_API_KEY", "")
        self.dashscope_base_url = dashscope_base_url or self._config_value(
            "DASHSCOPE_BASE_URL",
            "https://dashscope.aliyuncs.com/api/v1",
        )

        self.kling_access_key = kling_access_key or self._config_value("KLING_ACCESS_KEY", "")
        self.kling_secret_key = kling_secret_key or self._config_value("KLING_SECRET_KEY", "")
        self.kling_base_url = kling_base_url or self._config_value("KLING_BASE_URL", "")

        self.ark_api_key = ark_api_key or self._config_value("ARK_API_KEY", "")
        self.ark_base_url = ark_base_url or self._config_value("ARK_BASE_URL", "")

        self.wan27_r2v_client = self._build_wan27_r2v_client(model="wan2.7-r2v")

        # Optional clients, lazy initialized.
        self.Dashscope_client = None
        self.kling_client = None
        self.seedance_client = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_video(
        self,
        prompt: str,
        image_path: Optional[str],
        save_path: str,
        model: str = "wan2.7-r2v",
        duration: int = 5,
        shot_type: str = "multi",
        sound: str = "",
        video_ratio: str = "16:9",
        resolution: Optional[str] = None,
        last_image_path: Optional[str] = None,
        first_clip_path: Optional[str] = None,
        reference_image_path: Optional[str] = None,
        reference_image_paths: Optional[list[str]] = None,
        reference_video_paths: Optional[list[str]] = None,
        reference_audio_path: Optional[str] = None,
        audio_path: Optional[str] = None,
        negative_prompt: Optional[str] = None,
        prompt_extend: Optional[bool] = None,
        watermark: Optional[bool] = None,
        seed: Optional[int] = None,
        mode: str = "pro",
        cfg_scale: float = 0.5,
        generate_audio: Optional[bool] = None,
        audio: Optional[bool] = None,
    ) -> str:
        if not model:
            model = "wan2.7-r2v"

        if self._print_model_input():
            lines = [
                "---- VIDEO GENERATION REQUEST ----",
                f"Prompt: {prompt}",
                f"Image: {image_path}",
                f"Model: {model}",
                f"Duration: {duration}s",
                f"Video Ratio: {video_ratio}",
                f"Resolution: {resolution}",
                f"Save: {save_path}",
                "-" * 30,
            ]
            logger.info("\n%s", "\n".join(lines))

        model_lower = model.lower()

        # 你的目标配置：video: "wan2.7-r2v"
        # 只要是 wan2.7-r2v / wan2.7 / wan27，统一走 direct R2V。
        if self._is_wan27_r2v_model(model_lower):
            return self._generate_wan27_r2v(
                prompt=prompt,
                image_path=image_path,
                save_path=save_path,
                model="wan2.7-r2v",
                duration=duration,
                video_ratio=video_ratio,
                resolution=resolution,
                reference_image_path=reference_image_path,
                reference_image_paths=reference_image_paths,
                reference_video_paths=reference_video_paths,
                negative_prompt=negative_prompt,
                prompt_extend=prompt_extend,
                watermark=watermark,
                seed=seed,
            )

        # 其他视频模型只有真的被选到时才加载。
        if "kling" in model_lower:
            return self._generate_kling(
                prompt=prompt,
                image_path=image_path,
                save_path=save_path,
                model=model,
                duration=duration,
                sound=sound,
                mode=mode,
                cfg_scale=cfg_scale,
                negative_prompt=negative_prompt or "",
            )

        if "seedance" in model_lower:
            return self._generate_seedance(
                prompt=prompt,
                image_path=image_path,
                save_path=save_path,
                model=model,
                duration=duration,
                video_ratio=video_ratio,
                resolution=resolution,
                seed=seed,
                watermark=watermark,
                generate_audio=generate_audio,
            )

        if "wan" in model_lower or "happyhorse" in model_lower:
            # 如果有人选到了非 R2V 的 Wan/HappyHorse，尝试原始 DashScope 视频客户端。
            return self._generate_wan_dashscope(
                prompt=prompt,
                image_path=image_path,
                save_path=save_path,
                model=model,
                duration=duration,
                shot_type=shot_type,
                video_ratio=video_ratio,
                last_image_path=last_image_path,
                first_clip_path=first_clip_path,
                reference_image_path=reference_image_path,
                reference_image_paths=reference_image_paths,
                reference_video_paths=reference_video_paths,
                reference_audio_path=reference_audio_path,
                audio_path=audio_path,
                negative_prompt=negative_prompt,
                resolution=resolution,
                prompt_extend=prompt_extend,
                watermark=watermark if watermark is not None else False,
                seed=seed,
                audio=audio,
            )

        # 如果前端旧缓存传了未知模型，为了不中断你当前流程，fallback 到 wan2.7-r2v。
        logger.warning(
            "Unknown video model=%s. Fallback to wan2.7-r2v direct client.",
            model,
        )
        return self._generate_wan27_r2v(
            prompt=prompt,
            image_path=image_path,
            save_path=save_path,
            model="wan2.7-r2v",
            duration=duration,
            video_ratio=video_ratio,
            resolution=resolution,
            reference_image_path=reference_image_path,
            reference_image_paths=reference_image_paths,
            reference_video_paths=reference_video_paths,
            negative_prompt=negative_prompt,
            prompt_extend=prompt_extend,
            watermark=watermark,
            seed=seed,
        )

    # ------------------------------------------------------------------
    # Wan2.7-R2V direct route
    # ------------------------------------------------------------------

    def _generate_wan27_r2v(
        self,
        prompt: str,
        image_path: Optional[str],
        save_path: str,
        model: str,
        duration: int,
        video_ratio: str,
        resolution: Optional[str],
        reference_image_path: Optional[str],
        reference_image_paths: Optional[list[str]],
        reference_video_paths: Optional[list[str]],
        negative_prompt: Optional[str],
        prompt_extend: Optional[bool],
        watermark: Optional[bool],
        seed: Optional[int],
    ) -> str:
        logger.info("VideoClient routed to Wan2.7-R2V direct client: model=%s", model)

        reference_images = self._build_reference_images(
            image_path=image_path,
            reference_image_path=reference_image_path,
            reference_image_paths=reference_image_paths,
        )

        if not reference_images:
            raise ValueError(
                "wan2.7-r2v requires at least one generated/reference image, "
                "but image_path/reference_image_path/reference_image_paths are all empty."
            )

        # 按你的要求：首帧和参考图像都使用生成出来的图片。
        first_frame_url = image_path or reference_images[0]

        client = self.wan27_r2v_client

        # 兼容你当前的 video_wan27_r2v.py：
        # 1) 如果它实现了 generate_video，就优先调用 generate_video。
        # 2) 如果它实现的是 generate_single，就走 DashScope direct 参数。
        if hasattr(client, "generate_video"):
            return self._call_wan27_generate_video(
                client=client,
                prompt=prompt,
                image_path=image_path,
                save_path=save_path,
                model=model,
                duration=duration,
                video_ratio=video_ratio,
                resolution=resolution or "1080P",
                reference_image_path=reference_image_path,
                reference_image_paths=reference_images,
                reference_video_paths=reference_video_paths,
                negative_prompt=negative_prompt,
                prompt_extend=prompt_extend,
                watermark=watermark,
                seed=seed,
            )

        if hasattr(client, "generate_single"):
            result = client.generate_single(
                prompt=prompt,
                save_path=save_path,
                duration=duration,
                reference_videos=reference_video_paths,
                reference_images=reference_images,
                first_frame_url=first_frame_url,
                negative_prompt=negative_prompt,
                seed=seed,
                resolution=resolution or "1080P",
            )
            if not result:
                raise RuntimeError("Wan27R2VClient.generate_single returned empty result.")
            return str(result)

        raise RuntimeError(
            "Wan27R2VClient has neither generate_video nor generate_single. "
            "Please check backend/models/video_wan27_r2v.py"
        )

    def _call_wan27_generate_video(
        self,
        client: Any,
        prompt: str,
        image_path: Optional[str],
        save_path: str,
        model: str,
        duration: int,
        video_ratio: str,
        resolution: str,
        reference_image_path: Optional[str],
        reference_image_paths: list[str],
        reference_video_paths: Optional[list[str]],
        negative_prompt: Optional[str],
        prompt_extend: Optional[bool],
        watermark: Optional[bool],
        seed: Optional[int],
    ) -> str:
        """
        兼容不同版本 Wan27R2VClient.generate_video 的参数签名。
        """

        call_candidates = [
            {
                "prompt": prompt,
                "image_path": image_path,
                "save_path": save_path,
                "model": model,
                "duration": duration,
                "video_ratio": video_ratio,
                "resolution": resolution,
                "reference_image_path": reference_image_path,
                "reference_image_paths": reference_image_paths,
                "reference_video_paths": reference_video_paths,
                "negative_prompt": negative_prompt,
                "prompt_extend": prompt_extend,
                "watermark": watermark,
                "seed": seed,
            },
            {
                "prompt": prompt,
                "image_path": image_path,
                "save_path": save_path,
                "model": model,
                "duration": duration,
                "resolution": resolution,
                "reference_image_paths": reference_image_paths,
                "reference_video_paths": reference_video_paths,
                "negative_prompt": negative_prompt,
                "seed": seed,
            },
            {
                "prompt": prompt,
                "image_path": image_path,
                "save_path": save_path,
                "duration": duration,
                "resolution": resolution,
                "reference_image_paths": reference_image_paths,
                "negative_prompt": negative_prompt,
                "seed": seed,
            },
            {
                "prompt": prompt,
                "image_path": image_path,
                "save_path": save_path,
                "duration": duration,
            },
        ]

        last_error: Optional[Exception] = None
        for kwargs in call_candidates:
            clean_kwargs = {k: v for k, v in kwargs.items() if v is not None}
            try:
                result = client.generate_video(**clean_kwargs)
                if not result:
                    raise RuntimeError("Wan27R2VClient.generate_video returned empty result.")
                return str(result)
            except TypeError as e:
                last_error = e
                continue

        raise RuntimeError(f"Failed to call Wan27R2VClient.generate_video: {last_error}")

    # ------------------------------------------------------------------
    # Optional lazy routes
    # ------------------------------------------------------------------

    def _generate_wan_dashscope(
        self,
        prompt: str,
        image_path: Optional[str],
        save_path: str,
        model: str,
        duration: int,
        shot_type: str,
        video_ratio: str,
        last_image_path: Optional[str],
        first_clip_path: Optional[str],
        reference_image_path: Optional[str],
        reference_image_paths: Optional[list[str]],
        reference_video_paths: Optional[list[str]],
        reference_audio_path: Optional[str],
        audio_path: Optional[str],
        negative_prompt: Optional[str],
        resolution: Optional[str],
        prompt_extend: Optional[bool],
        watermark: bool,
        seed: Optional[int],
        audio: Optional[bool],
    ) -> str:
        logger.info("VideoClient routed to original Wan/DashScope SDK: model=%s", model)
        client = self._get_dashscope_video_client()

        return client.generate_video(
            prompt=prompt,
            image_path=image_path,
            save_path=save_path,
            model=model,
            duration=duration,
            shot_type=shot_type,
            video_ratio=video_ratio,
            last_image_path=last_image_path,
            first_clip_path=first_clip_path,
            reference_image_path=reference_image_path,
            reference_image_paths=reference_image_paths,
            reference_video_paths=reference_video_paths,
            reference_audio_path=reference_audio_path,
            audio_path=audio_path,
            negative_prompt=negative_prompt,
            resolution=resolution,
            prompt_extend=prompt_extend,
            watermark=watermark,
            seed=seed,
            audio=audio,
        )

    def _generate_kling(
        self,
        prompt: str,
        image_path: Optional[str],
        save_path: str,
        model: str,
        duration: int = 5,
        sound: str = "",
        mode: str = "pro",
        cfg_scale: float = 0.5,
        negative_prompt: str = "",
    ) -> str:
        logger.info("VideoClient routed to Kling: model=%s", model)
        client = self._get_kling_client()

        return client.generate_video(
            prompt=prompt,
            image_path=image_path,
            save_path=save_path,
            model=model,
            duration=duration,
            sound=sound,
            mode=mode,
            cfg_scale=cfg_scale,
            negative_prompt=negative_prompt,
        )

    def _generate_seedance(
        self,
        prompt: str,
        image_path: Optional[str],
        save_path: str,
        model: str,
        duration: int = 5,
        video_ratio: str = "16:9",
        resolution: Optional[str] = None,
        seed: Optional[int] = None,
        watermark: Optional[bool] = None,
        generate_audio: Optional[bool] = None,
    ) -> str:
        logger.info("VideoClient routed to Seedance: model=%s", model)
        client = self._get_seedance_client()

        return client.generate_video(
            prompt=prompt,
            image_path=image_path,
            save_path=save_path,
            model=model,
            duration=duration,
            ratio=video_ratio,
            resolution=resolution or "720p",
            seed=seed,
            watermark=watermark,
            generate_audio=generate_audio,
        )

    # ------------------------------------------------------------------
    # Lazy client builders
    # ------------------------------------------------------------------

    def _build_wan27_r2v_client(self, model: str = "wan2.7-r2v") -> Any:
        """
        兼容不同版本 Wan27R2VClient 构造函数。
        """
        candidates = [
            {
                "api_key": self.dashscope_api_key,
                "base_url": self.dashscope_base_url,
                "model": model,
            },
            {
                "api_key": self.dashscope_api_key,
                "base_url": self.dashscope_base_url,
            },
            {
                "api_key": self.dashscope_api_key,
            },
            {},
        ]

        last_error: Optional[Exception] = None
        for kwargs in candidates:
            clean_kwargs = {k: v for k, v in kwargs.items() if v}
            try:
                return Wan27R2VClient(**clean_kwargs)
            except TypeError as e:
                last_error = e
                continue

        raise RuntimeError(f"Failed to initialize Wan27R2VClient: {last_error}")

    def _get_dashscope_video_client(self) -> Any:
        if self.Dashscope_client is not None:
            return self.Dashscope_client

        try:
            from models.video_dashscope import DashscopeVideoClient
        except ImportError:
            try:
                from video_dashscope import DashscopeVideoClient  # type: ignore
            except ImportError as e:
                raise RuntimeError(
                    "当前 workflow 选择了 Wan/DashScope 非 R2V 视频模型，"
                    "但项目里找不到 video_dashscope.py 或 DashscopeVideoClient。\n"
                    "如果你只想用 wan2.7-r2v，请把 config.yaml 的 models.video "
                    "设为 'wan2.7-r2v'，并清空前端 localStorage 后重新选择模型。"
                ) from e

        self.Dashscope_client = DashscopeVideoClient(
            api_key=self.dashscope_api_key,
            base_url=self.dashscope_base_url,
        )
        return self.Dashscope_client

    def _get_kling_client(self) -> Any:
        if self.kling_client is not None:
            return self.kling_client

        try:
            from models.video_kling import KlingVideoClient
        except ImportError:
            try:
                from video_kling import KlingVideoClient  # type: ignore
            except ImportError as e:
                raise RuntimeError(
                    "当前 workflow 选择了 Kling 视频模型，但项目里找不到 "
                    "video_kling.py 或 KlingVideoClient。"
                ) from e

        self.kling_client = KlingVideoClient(
            access_key=self.kling_access_key,
            secret_key=self.kling_secret_key,
            base_url=self.kling_base_url,
        )
        return self.kling_client

    def _get_seedance_client(self) -> Any:
        if self.seedance_client is not None:
            return self.seedance_client

        try:
            from models.video_seedance import SeedanceVideoClient
        except ImportError:
            try:
                from video_seedance import SeedanceVideoClient  # type: ignore
            except ImportError as e:
                raise RuntimeError(
                    "当前 workflow 选择了 Seedance 视频模型，但项目里找不到 "
                    "video_seedance.py 或 SeedanceVideoClient。"
                ) from e

        self.seedance_client = SeedanceVideoClient(
            api_key=self.ark_api_key,
            base_url=self.ark_base_url,
        )
        return self.seedance_client

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_reference_images(
        self,
        image_path: Optional[str],
        reference_image_path: Optional[str],
        reference_image_paths: Optional[list[str]],
    ) -> list[str]:
        """
        Wan2.7-R2V 至少需要 reference_image。
        这里把 image_path 也加入 reference_images，并把它作为 first_frame。
        """
        refs: list[str] = []

        if reference_image_paths:
            refs.extend([p for p in reference_image_paths if p])

        if reference_image_path:
            refs.append(reference_image_path)

        if image_path:
            refs.insert(0, image_path)

        # 去重但保序
        seen = set()
        unique_refs = []
        for p in refs:
            if not p:
                continue
            key = str(p)
            if key in seen:
                continue
            seen.add(key)
            unique_refs.append(key)

        return unique_refs

    def _is_wan27_r2v_model(self, model_lower: str) -> bool:
        if model_lower in {"wan2.7-r2v", "wan2.7", "wan27", "wan-2.7-r2v"}:
            return True
        if "wan2.7" in model_lower and "r2v" in model_lower:
            return True
        if "wan27" in model_lower and "r2v" in model_lower:
            return True
        return False

    def _config_value(self, name: str, default: Any = None) -> Any:
        if Config is None:
            return default
        return getattr(Config, name, default)

    def _print_model_input(self) -> bool:
        if Config is None:
            return False
        return bool(getattr(Config, "PRINT_MODEL_INPUT", False))
