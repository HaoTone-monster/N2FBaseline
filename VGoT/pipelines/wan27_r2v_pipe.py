import os
import time
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any

import requests

logger = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com"
_UPLOAD_POLICY_URL = "https://dashscope.aliyuncs.com/api/v1/uploads"
_CREATE_ENDPOINT = "/api/v1/services/aigc/video-generation/video-synthesis"
_QUERY_ENDPOINT = "/api/v1/tasks/{task_id}"


class Wan27R2VPipe:
    """
    统一成和原 LTX23_pipe 类似的接口：
        predict(prompt, image_path, video_save_path, size=(w, h))

    注意：
    - wan2.7-r2v 不能只传 first_frame
    - 这里会把同一张 Nanobanana2 / keyframe 图同时作为：
        1) reference_image
        2) first_frame
      一起传入
    """

    def __init__(self, args):
        self.args = args
        self.api_key = (
            getattr(args, "wan_api_key", None)
            or os.environ.get("DASHSCOPE_API_KEY", "")
        )
        self.base_url = getattr(args, "wan_base_url", _DEFAULT_BASE_URL).rstrip("/")
        self.model = getattr(args, "wan_model", "wan2.7-r2v")
        self.resolution = getattr(args, "wan_resolution", "1080P")
        self.duration = int(getattr(args, "wan_duration", 5))
        self.seed = getattr(args, "wan_seed", None)
        self.watermark = bool(getattr(args, "wan_watermark", False))
        self.prompt_extend = bool(getattr(args, "wan_prompt_extend", False))
        self.poll_interval = int(getattr(args, "wan_poll_interval", 10))
        self.poll_timeout = int(getattr(args, "wan_poll_timeout", 1800))
        self.negative_prompt = getattr(
            args,
            "wan_negative_prompt",
            "low quality, blurry, flickering, distorted body, bad anatomy, unstable camera, "
            "watermark, text artifacts, extra limbs, broken face, chaotic background",
        )

        if not self.api_key:
            raise ValueError(
                "未找到 Wan/DashScope API Key。请设置环境变量 DASHSCOPE_API_KEY，"
                "或在参数里传 --wan_api_key。"
            )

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

        self._upload_cache: Dict[str, str] = {}

    def predict(self, prompt, image_path, video_save_path, size=(576, 320)):
        image_path = str(Path(image_path).resolve())
        video_save_path = str(Path(video_save_path).resolve())
        Path(video_save_path).parent.mkdir(parents=True, exist_ok=True)

        resolution = self._pick_resolution(size)

        logger.info(
            "[VGoT -> Wan2.7] start  image=%s  save=%s  resolution=%s",
            image_path, video_save_path, resolution
        )

        image_url = self._ensure_single_url(image_path)
        if not image_url:
            raise RuntimeError(f"上传 keyframe 失败：{image_path}")

        task_id = self._create_task(
            prompt=prompt,
            reference_images=[image_url],
            first_frame_url=image_url,
            duration=self.duration,
            resolution=resolution,
            negative_prompt=self.negative_prompt,
            seed=self.seed,
        )
        if not task_id:
            raise RuntimeError("Wan2.7 创建任务失败。")

        video_url = self._poll_task(task_id)
        if not video_url:
            raise RuntimeError(f"Wan2.7 任务失败或超时：task_id={task_id}")

        ok = self._download_video(video_url, video_save_path)
        if not ok:
            raise RuntimeError(f"Wan2.7 视频下载失败：{video_url}")

        return video_save_path

    def _pick_resolution(self, size):
        if self.resolution:
            return self.resolution
        w, h = size
        long_side = max(int(w), int(h))
        return "1080P" if long_side >= 1000 else "720P"

    def _get_upload_policy(self):
        resp = requests.get(
            _UPLOAD_POLICY_URL,
            headers={"Authorization": f"Bearer {self.api_key}"},
            params={"action": "getPolicy", "model": self.model},
            timeout=30,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"获取上传凭证失败: status={resp.status_code}, body={resp.text}")
        data = resp.json().get("data")
        if not data:
            raise RuntimeError(f"上传凭证响应格式异常: {resp.text}")
        return data

    def _is_local_path(self, value: str) -> bool:
        if not value:
            return False
        return not value.startswith(("http://", "https://", "oss://"))

    def _ensure_single_url(self, value: Optional[str]) -> Optional[str]:
        if not value:
            return None
        if self._is_local_path(value):
            return self._upload_local_file(value)
        return value

    def _upload_local_file(self, local_path: str) -> str:
        abs_path = os.path.abspath(local_path)
        if abs_path in self._upload_cache:
            return self._upload_cache[abs_path]

        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"本地文件不存在: {abs_path}")

        policy = self._get_upload_policy()
        stem = Path(abs_path).stem
        suffix = Path(abs_path).suffix
        timestamp = int(time.time() * 1000)
        unique_name = f"{stem}_{timestamp}{suffix}"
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
        return oss_url

    def _build_media_array(self, reference_images: Optional[List[str]], first_frame_url: Optional[str]):
        media = []
        for url in (reference_images or []):
            media.append({"type": "reference_image", "url": url})
        if first_frame_url:
            media.append({"type": "first_frame", "url": first_frame_url})
        return media

    def _create_task(
        self,
        prompt: str,
        reference_images: Optional[List[str]],
        first_frame_url: Optional[str],
        duration: int,
        resolution: str,
        negative_prompt: Optional[str],
        seed: Optional[int],
    ) -> Optional[str]:
        media = self._build_media_array(reference_images, first_frame_url)
        if not media:
            raise RuntimeError("Wan2.7 media 为空。")

        payload: Dict[str, Any] = {
            "model": self.model,
            "input": {
                "prompt": prompt,
                "media": media,
            },
            "parameters": {
                "resolution": resolution,
                "duration": duration,
                "prompt_extend": self.prompt_extend,
                "watermark": self.watermark,
            },
        }
        if negative_prompt:
            payload["input"]["negative_prompt"] = negative_prompt
        if seed is not None:
            payload["parameters"]["seed"] = seed

        url = self.base_url + _CREATE_ENDPOINT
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

    def _poll_task(self, task_id: str) -> Optional[str]:
        url = self.base_url + _QUERY_ENDPOINT.format(task_id=task_id)
        start = time.time()

        while True:
            elapsed = int(time.time() - start)
            if elapsed > self.poll_timeout:
                raise TimeoutError(f"任务轮询超时，已等待 {elapsed}s")

            resp = self._query_session.get(url, timeout=30)
            if resp.status_code != 200:
                time.sleep(self.poll_interval)
                continue

            data = resp.json()
            output = data.get("output", {})
            status = output.get("task_status", "UNKNOWN")

            if status == "SUCCEEDED":
                video_url = output.get("video_url")
                if not video_url:
                    raise RuntimeError(f"任务成功但没有 video_url: {data}")
                return video_url

            if status == "FAILED":
                raise RuntimeError(
                    f"任务失败: code={output.get('code')}, message={output.get('message')}"
                )

            if status in ["CANCELED", "UNKNOWN"]:
                raise RuntimeError(f"任务异常结束: status={status}, output={output}")

            time.sleep(self.poll_interval)

    def _download_video(self, video_url: str, output_path: str) -> bool:
        headers = {}
        if video_url.startswith("oss://"):
            headers["Authorization"] = f"Bearer {self.api_key}"
            headers["X-DashScope-OssResourceResolve"] = "enable"

        try:
            resp = requests.get(video_url, headers=headers, stream=True, timeout=1800)
        except requests.exceptions.InvalidSchema:
            raise RuntimeError("返回的 video_url 是 oss://，requests 无法直接识别这个协议。")

        if resp.status_code != 200:
            raise RuntimeError(f"视频下载失败: status={resp.status_code}, body={resp.text[:500]}")

        downloaded = 0
        with open(output_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)

        if downloaded <= 1024:
            raise RuntimeError(f"下载文件过小，可能不是有效视频: {output_path}, size={downloaded} bytes")

        return True
