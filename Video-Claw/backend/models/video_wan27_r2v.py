# -*- coding: utf-8 -*-
"""
Wan2.7-R2V direct client for Video-Claw / AIGC-Claw.

This is adapted from the user's standalone DashScope wan2.7-r2v test/client.
Key behavior for the user's requirement:
- the generated image is passed as BOTH reference_image and first_frame
- local files are uploaded to DashScope temporary OSS automatically
- output video is downloaded to save_path
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

try:
    from config import Config
except Exception:
    Config = None  # type: ignore

logger = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com"
_CREATE_ENDPOINT = "/api/v1/services/aigc/video-generation/video-synthesis"
_QUERY_ENDPOINT = "/api/v1/tasks/{task_id}"
_UPLOAD_POLICY_URL = "https://dashscope.aliyuncs.com/api/v1/uploads"
_DEFAULT_MODEL = "wan2.7-r2v"
_DEFAULT_NEGATIVE = (
    "low quality, blurry, flickering, distorted body, bad anatomy, unstable camera, "
    "watermark, text artifacts, extra limbs, broken face, chaotic background"
)


class Wan27R2VClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = _DEFAULT_MODEL,
        resolution: str = "1080P",
        watermark: bool = False,
        prompt_extend: bool = False,
        poll_interval: int = 10,
        poll_timeout: int = 1800,
    ) -> None:
        cfg_key = getattr(Config, "DASHSCOPE_API_KEY", "") if Config else ""
        cfg_url = getattr(Config, "DASHSCOPE_BASE_URL", "") if Config else ""
        self.api_key = api_key or os.environ.get("DASHSCOPE_API_KEY") or cfg_key
        # Config.DASHSCOPE_BASE_URL in Video-Claw may be https://dashscope.aliyuncs.com/api/v1;
        # this direct endpoint wants host only.
        raw_base = base_url or os.environ.get("DASHSCOPE_BASE_URL") or cfg_url or _DEFAULT_BASE_URL
        self.base_url = self._normalize_base_url(raw_base)
        self.model = model or _DEFAULT_MODEL
        self.resolution = resolution
        self.watermark = watermark
        self.prompt_extend = prompt_extend
        self.poll_interval = poll_interval
        self.poll_timeout = poll_timeout
        self._upload_cache: Dict[str, str] = {}

        if not self.api_key:
            raise ValueError("DASHSCOPE_API_KEY is empty. Please set env or config.yaml api_providers.dashscope.api_key.")

        self._session = requests.Session()
        self._session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-DashScope-Async": "enable",
            "X-DashScope-OssResourceResolve": "enable",
        })
        self._query_session = requests.Session()
        self._query_session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "X-DashScope-OssResourceResolve": "enable",
        })

    @staticmethod
    def _normalize_base_url(url: str) -> str:
        url = (url or _DEFAULT_BASE_URL).rstrip("/")
        for suffix in ("/api/v1", "/api/v1/"):
            if url.endswith(suffix.rstrip("/")):
                url = url[: -len(suffix.rstrip("/"))]
        return url or _DEFAULT_BASE_URL

    def generate_video(
        self,
        prompt: str,
        image_path: Optional[str],
        save_path: str,
        model: str = _DEFAULT_MODEL,
        duration: int = 5,
        video_ratio: str = "16:9",
        resolution: Optional[str] = None,
        reference_image_path: Optional[str] = None,
        reference_image_paths: Optional[List[str]] = None,
        reference_video_paths: Optional[List[str]] = None,
        negative_prompt: Optional[str] = None,
        seed: Optional[int] = None,
        prompt_extend: Optional[bool] = None,
        watermark: Optional[bool] = None,
        **kwargs: Any,
    ) -> str:
        """
        Compatible with VideoClient.generate_video. Returns a URL-like marker/path;
        the important side effect is saving video to save_path.
        """
        del video_ratio, kwargs
        model = model or self.model or _DEFAULT_MODEL
        resolution = resolution or self.resolution
        prompt_extend = self.prompt_extend if prompt_extend is None else prompt_extend
        watermark = self.watermark if watermark is None else watermark

        # Main reference image: generated storyboard/frame image.
        primary = image_path or reference_image_path
        refs: List[str] = []
        if reference_image_paths:
            refs.extend([p for p in reference_image_paths if p])
        if reference_image_path:
            refs.append(reference_image_path)
        if primary:
            refs.append(primary)

        # De-duplicate but preserve order.
        seen = set()
        refs = [p for p in refs if not (p in seen or seen.add(p))]
        if not refs:
            raise ValueError("wan2.7-r2v requires at least one generated/reference image path.")

        first_frame = primary or refs[0]
        return self.generate_single(
            prompt=prompt,
            save_path=save_path,
            duration=duration,
            reference_images=refs,
            reference_videos=reference_video_paths,
            first_frame_url=first_frame,
            negative_prompt=negative_prompt or _DEFAULT_NEGATIVE,
            seed=seed,
            resolution=resolution,
            model=model,
            prompt_extend=prompt_extend,
            watermark=watermark,
        )

    def generate_single(
        self,
        prompt: str,
        save_path: str,
        duration: int = 5,
        reference_videos: Optional[List[str]] = None,
        reference_images: Optional[List[str]] = None,
        first_frame_url: Optional[str] = None,
        negative_prompt: Optional[str] = None,
        seed: Optional[int] = None,
        resolution: Optional[str] = None,
        model: Optional[str] = None,
        prompt_extend: Optional[bool] = None,
        watermark: Optional[bool] = None,
    ) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        model = model or self.model
        reference_videos = self._ensure_urls(reference_videos, model=model)
        reference_images = self._ensure_urls(reference_images, model=model)
        first_frame_url = self._ensure_single_url(first_frame_url, model=model)

        media = self._build_media_array(reference_videos, reference_images, first_frame_url)
        if not media:
            raise ValueError("wan2.7-r2v media is empty. Need reference_image/reference_video; first_frame alone is not enough.")

        task_id = self._create_task(
            prompt=prompt,
            media=media,
            duration=duration,
            resolution=resolution or self.resolution,
            negative_prompt=negative_prompt,
            seed=seed,
            model=model,
            prompt_extend=self.prompt_extend if prompt_extend is None else prompt_extend,
            watermark=self.watermark if watermark is None else watermark,
        )
        video_url = self._poll_task(task_id)
        self._download_video(video_url, save_path)
        return video_url

    def _get_upload_policy(self, model: str) -> dict:
        resp = requests.get(
            _UPLOAD_POLICY_URL,
            headers={"Authorization": f"Bearer {self.api_key}"},
            params={"action": "getPolicy", "model": model},
            timeout=30,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"获取上传凭证失败: status={resp.status_code}, body={resp.text}")
        data = resp.json().get("data")
        if not data:
            raise RuntimeError(f"上传凭证响应格式异常: {resp.text}")
        return data

    def _upload_local_file(self, local_path: str, model: str) -> str:
        abs_path = os.path.abspath(local_path)
        if abs_path in self._upload_cache:
            return self._upload_cache[abs_path]
        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"本地文件不存在: {abs_path}")

        policy = self._get_upload_policy(model)
        p = Path(abs_path)
        unique_name = f"{p.stem}_{int(time.time() * 1000)}{p.suffix}"
        key = f"{policy['upload_dir']}/{unique_name}"

        with open(abs_path, "rb") as f:
            files = {
                "OSSAccessKeyId": (None, policy["oss_access_key_id"]),
                "Signature": (None, policy["signature"]),
                "policy": (None, policy["policy"]),
                "x-oss-object-acl": (None, policy["x_oss_object_acl"]),
                "x-oss-forbid-overwrite": (None, policy["x_oss_forbid_overwrite"]),
                "key": (None, key),
                "success_action_status": (None, "200"),
                "file": (unique_name, f),
            }
            resp = requests.post(policy["upload_host"], files=files, timeout=300)
        if resp.status_code != 200:
            raise RuntimeError(f"上传文件失败: status={resp.status_code}, body={resp.text[:500]}")

        oss_url = f"oss://{key}"
        self._upload_cache[abs_path] = oss_url
        logger.info("Wan27R2V upload success: %s -> %s", p.name, oss_url)
        return oss_url

    @staticmethod
    def _is_local_path(url: str) -> bool:
        return bool(url) and not url.startswith(("http://", "https://", "oss://"))

    def _ensure_single_url(self, url: Optional[str], model: str) -> Optional[str]:
        if not url:
            return None
        if self._is_local_path(url):
            return self._upload_local_file(url, model=model)
        return url

    def _ensure_urls(self, urls: Optional[List[str]], model: str) -> Optional[List[str]]:
        if not urls:
            return None
        out = []
        for u in urls:
            converted = self._ensure_single_url(u, model=model)
            if converted:
                out.append(converted)
        return out or None

    @staticmethod
    def _build_media_array(
        reference_videos: Optional[List[str]],
        reference_images: Optional[List[str]],
        first_frame_url: Optional[str],
    ) -> List[dict]:
        media: List[dict] = []
        for url in reference_videos or []:
            media.append({"type": "reference_video", "url": url})
        for url in reference_images or []:
            media.append({"type": "reference_image", "url": url})
        # User explicitly requested: set first frame to the generated image too.
        if first_frame_url:
            media.append({"type": "first_frame", "url": first_frame_url})
        return media

    def _create_task(
        self,
        prompt: str,
        media: List[dict],
        duration: int,
        resolution: str,
        negative_prompt: Optional[str],
        seed: Optional[int],
        model: str,
        prompt_extend: bool,
        watermark: bool,
    ) -> str:
        payload: Dict[str, Any] = {
            "model": model,
            "input": {"prompt": prompt, "media": media},
            "parameters": {
                "resolution": resolution,
                "duration": duration,
                "prompt_extend": prompt_extend,
                "watermark": watermark,
            },
        }
        if negative_prompt:
            payload["input"]["negative_prompt"] = negative_prompt
        if seed is not None:
            payload["parameters"]["seed"] = seed

        url = self.base_url + _CREATE_ENDPOINT
        logger.info("Wan27R2V create task: model=%s, media=%s, save model endpoint=%s", model, [m['type'] for m in media], url)
        resp = self._session.post(url, json=payload, timeout=60)
        if resp.status_code != 200:
            raise RuntimeError(f"创建任务请求失败: status={resp.status_code}, body={resp.text}")
        data = resp.json()
        if data.get("code"):
            raise RuntimeError(f"创建任务业务失败: code={data.get('code')}, message={data.get('message')}")
        task_id = data.get("output", {}).get("task_id")
        if not task_id:
            raise RuntimeError(f"响应中没有 task_id: {data}")
        return task_id

    def _poll_task(self, task_id: str) -> str:
        url = self.base_url + _QUERY_ENDPOINT.format(task_id=task_id)
        start = time.time()
        while True:
            elapsed = int(time.time() - start)
            if elapsed > self.poll_timeout:
                raise TimeoutError(f"任务轮询超时，已等待 {elapsed}s: task_id={task_id}")
            resp = self._query_session.get(url, timeout=30)
            if resp.status_code != 200:
                logger.warning("Wan27R2V poll failed: status=%s body=%s", resp.status_code, resp.text[:300])
                time.sleep(self.poll_interval)
                continue
            data = resp.json()
            output = data.get("output", {})
            status = output.get("task_status", "UNKNOWN")
            logger.info("Wan27R2V task %s status=%s elapsed=%ss", task_id, status, elapsed)
            if status == "SUCCEEDED":
                video_url = output.get("video_url")
                if not video_url:
                    raise RuntimeError(f"任务成功但没有 video_url: {data}")
                return video_url
            if status == "FAILED":
                raise RuntimeError(f"任务失败: code={output.get('code')}, message={output.get('message')}")
            if status in ("CANCELED", "UNKNOWN"):
                raise RuntimeError(f"任务异常结束: status={status}, output={output}")
            time.sleep(self.poll_interval)

    def _download_video(self, video_url: str, save_path: str) -> None:
        headers: Dict[str, str] = {}
        if video_url.startswith("oss://"):
            headers["Authorization"] = f"Bearer {self.api_key}"
            headers["X-DashScope-OssResourceResolve"] = "enable"
        resp = requests.get(video_url, headers=headers, stream=True, timeout=1800)
        if resp.status_code != 200:
            raise RuntimeError(f"视频下载失败: status={resp.status_code}, body={resp.text[:500]}")
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        downloaded = 0
        with open(save_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
        if downloaded <= 1024:
            raise RuntimeError(f"下载文件过小，可能不是有效视频: {save_path}, size={downloaded} bytes")
        logger.info("Wan27R2V video saved: %s (%.2f MB)", save_path, downloaded / 1024 / 1024)
