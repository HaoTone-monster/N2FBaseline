import os
import time
import logging
import asyncio
import requests
from pathlib import Path
from typing import List, Optional, Dict, Any

from interfaces.video_output import VideoOutput
from utils.rate_limiter import RateLimiter

logger = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com"
_UPLOAD_POLICY_URL = "https://dashscope.aliyuncs.com/api/v1/uploads"
_CREATE_ENDPOINT = "/api/v1/services/aigc/video-generation/video-synthesis"
_QUERY_ENDPOINT = "/api/v1/tasks/{task_id}"


class VideoGeneratorWan27R2VDashScope:
    """
    ViMax 的 Wan2.7-R2V 视频生成适配器。

    设计说明：
    1. ViMax 传进来的 reference_image_paths 里，通常第 0 张就是 Nanobanana 生成的 first_frame。
    2. Wan2.7-R2V 需要 reference_image，且你要求 first_frame 和 reference_image 都用同一张图。
    3. 因此这里统一使用 reference_image_paths[0] 作为：
       - reference_image
       - first_frame
    4. 如果 reference_image_paths 里有第二张图（比如 last_frame），本适配器先忽略。
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = _DEFAULT_BASE_URL,
        model: str = "wan2.7-r2v",
        resolution: str = "1080P",
        duration: int = 5,
        watermark: bool = False,
        prompt_extend: bool = False,
        seed: Optional[int] = 12345,
        poll_interval: int = 10,
        poll_timeout: int = 1800,
        request_timeout: int = 60,
        download_timeout: int = 1800,
        negative_prompt: Optional[str] = None,
        rate_limiter: Optional[RateLimiter] = None,
    ):
        self.api_key = api_key or os.environ.get("DASHSCOPE_API_KEY")
        if not self.api_key:
            raise ValueError(
                "未找到 DASHSCOPE_API_KEY。请设置环境变量 DASHSCOPE_API_KEY，"
                "或在 yaml 的 video_generator.init_args.api_key 中提供。"
            )

        self.base_url = base_url.rstrip("/")
        self.model = model
        self.resolution = resolution
        self.duration = int(duration)
        self.watermark = bool(watermark)
        self.prompt_extend = bool(prompt_extend)
        self.seed = seed
        self.poll_interval = int(poll_interval)
        self.poll_timeout = int(poll_timeout)
        self.request_timeout = int(request_timeout)
        self.download_timeout = int(download_timeout)
        self.negative_prompt = negative_prompt or (
            "low quality, blurry, flickering, distorted body, bad anatomy, "
            "unstable camera, watermark, text artifacts, extra limbs, "
            "broken face, chaotic background"
        )
        self.rate_limiter = rate_limiter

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

        # 本地文件上传缓存：避免同一张 first_frame 重复上传
        self._upload_cache: Dict[str, str] = {}

    # ------------------------------------------------------------------ #
    # 上传相关
    # ------------------------------------------------------------------ #

    def _get_upload_policy(self) -> dict:
        resp = requests.get(
            _UPLOAD_POLICY_URL,
            headers={"Authorization": f"Bearer {self.api_key}"},
            params={"action": "getPolicy", "model": self.model},
            timeout=60,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"获取上传凭证失败: status={resp.status_code}, body={resp.text}"
            )

        data = resp.json().get("data")
        if not data:
            raise RuntimeError(f"上传凭证响应格式异常: {resp.text}")
        return data

    def _is_local_path(self, url: str) -> bool:
        return bool(url) and not url.startswith(("http://", "https://", "oss://"))

    def _upload_local_file(self, local_path: str) -> str:
        abs_path = os.path.abspath(local_path)

        if abs_path in self._upload_cache:
            return self._upload_cache[abs_path]

        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"本地文件不存在: {abs_path}")

        policy = self._get_upload_policy()

        file_name = Path(abs_path).name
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
            resp = requests.post(
                policy["upload_host"],
                files=files,
                timeout=300,
            )

        if resp.status_code != 200:
            raise RuntimeError(
                f"上传文件失败: status={resp.status_code}, body={resp.text[:500]}"
            )

        oss_url = f"oss://{key}"
        self._upload_cache[abs_path] = oss_url
        return oss_url

    def _ensure_single_url(self, url: Optional[str]) -> Optional[str]:
        if not url:
            return None
        if self._is_local_path(url):
            return self._upload_local_file(url)
        return url

    # ------------------------------------------------------------------ #
    # 任务创建/轮询/下载
    # ------------------------------------------------------------------ #

    def _create_task(
        self,
        prompt: str,
        reference_image_url: str,
        first_frame_url: str,
        resolution: Optional[str] = None,
        duration: Optional[int] = None,
        seed: Optional[int] = None,
        negative_prompt: Optional[str] = None,
    ) -> str:
        url = self.base_url + _CREATE_ENDPOINT

        payload = {
            "model": self.model,
            "input": {
                "prompt": prompt,
                "media": [
                    {
                        "type": "reference_image",
                        "url": reference_image_url,
                    },
                    {
                        "type": "first_frame",
                        "url": first_frame_url,
                    }
                ],
                "negative_prompt": negative_prompt or self.negative_prompt,
            },
            "parameters": {
                "resolution": resolution or self.resolution,
                "duration": duration or self.duration,
                "prompt_extend": self.prompt_extend,
                "watermark": self.watermark,
            },
        }

        final_seed = self.seed if seed is None else seed
        if final_seed is not None:
            payload["parameters"]["seed"] = final_seed

        resp = self._session.post(
            url,
            json=payload,
            timeout=self.request_timeout,
        )

        if resp.status_code != 200:
            debug_dir = Path("/home/dancer/pro/novel2film/Vimax/ViMax/debug_wan_failed_prompts")
            debug_dir.mkdir(parents=True, exist_ok=True)

            ts = time.strftime("%Y%m%d_%H%M%S")
            debug_path = debug_dir / f"failed_wan_prompt_{ts}.txt"

            with open(debug_path, "w", encoding="utf-8") as f:
                f.write("PROMPT:\n")
                f.write(str(prompt))
                f.write("\n\nIMAGE_PATH:\n")
                f.write(str(reference_image_url) if reference_image_url else "None")
                f.write("\n\nSTATUS_CODE:\n")
                f.write(str(resp.status_code))
                f.write("\n\nRESPONSE_BODY:\n")
                f.write(resp.text)

            print(f"[ERROR] DashScope request failed. Debug prompt saved to: {debug_path}")

            raise RuntimeError(
                f"创建任务失败: status={resp.status_code}, body={resp.text}"
            )
        
        # if resp.status_code != 200:
        #     raise RuntimeError(
        #         f"创建任务失败: status={resp.status_code}, body={resp.text[:500]}"
        #     )

        data = resp.json()
        if data.get("code"):
            raise RuntimeError(
                f"创建任务业务失败: code={data.get('code')}, message={data.get('message')}"
            )

        task_id = data.get("output", {}).get("task_id")
        if not task_id:
            raise RuntimeError(f"响应中没有 task_id: {data}")

        return task_id

    def _poll_task(self, task_id: str) -> str:
        url = self.base_url + _QUERY_ENDPOINT.format(task_id=task_id)
        start_time = time.time()

        while True:
            elapsed = int(time.time() - start_time)
            if elapsed > self.poll_timeout:
                raise TimeoutError(f"任务轮询超时，已等待 {elapsed}s")

            resp = self._query_session.get(url, timeout=60)
            if resp.status_code != 200:
                logger.warning(
                    "查询任务状态失败: status=%s, body=%s",
                    resp.status_code, resp.text[:300]
                )
                time.sleep(self.poll_interval)
                continue

            data = resp.json()
            output = data.get("output", {})
            status = output.get("task_status", "UNKNOWN")

            logger.info("[Wan2.7] task_id=%s status=%s elapsed=%ss", task_id, status, elapsed)

            if status == "SUCCEEDED":
                video_url = output.get("video_url")
                if not video_url:
                    raise RuntimeError(f"任务成功但没有 video_url: {data}")
                return video_url

            if status == "FAILED":
                raise RuntimeError(
                    f"任务失败: code={output.get('code')}, message={output.get('message')}"
                )

            if status in ("CANCELED", "UNKNOWN"):
                raise RuntimeError(f"任务异常结束: status={status}, output={output}")

            time.sleep(self.poll_interval)

    def _download_video(self, video_url: str, save_path: str) -> str:
        save_path = str(Path(save_path).resolve())
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)

        headers = {}
        if video_url.startswith("oss://"):
            headers["Authorization"] = f"Bearer {self.api_key}"
            headers["X-DashScope-OssResourceResolve"] = "enable"

        resp = requests.get(
            video_url,
            headers=headers,
            stream=True,
            timeout=self.download_timeout,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"视频下载失败: status={resp.status_code}, body={resp.text[:500]}"
            )

        downloaded = 0
        with open(save_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)

        if downloaded <= 1024:
            raise RuntimeError(f"下载文件过小，可能不是有效视频: {save_path}, size={downloaded}")

        return save_path

    # ------------------------------------------------------------------ #
    # ViMax 适配接口
    # ------------------------------------------------------------------ #

    def _generate_single_sync(
        self,
        prompt: str,
        reference_image_paths: List[str],
        save_path: str,
        **kwargs,
    ) -> str:
        if not reference_image_paths:
            raise ValueError("Wan2.7-R2V 需要至少一张参考图。")

        # 按你的要求：用 Nanobanana 生成的首帧图，同时作为 reference_image 和 first_frame
        first_image_path = reference_image_paths[0]

        if len(reference_image_paths) > 1:
            logger.warning(
                "Wan2.7-R2V 当前适配器忽略额外参考图，仅使用第 1 张图同时作为 reference_image 和 first_frame: %s",
                first_image_path,
            )

        reference_image_url = self._ensure_single_url(first_image_path)
        first_frame_url = self._ensure_single_url(first_image_path)

        task_id = self._create_task(
            prompt=prompt,
            reference_image_url=reference_image_url,
            first_frame_url=first_frame_url,
            resolution=kwargs.get("resolution"),
            duration=kwargs.get("duration"),
            seed=kwargs.get("seed"),
            negative_prompt=kwargs.get("negative_prompt"),
        )

        video_url = self._poll_task(task_id)
        return self._download_video(video_url, save_path)

    async def generate_single_video(
        self,
        prompt: str,
        reference_image_paths: List[str],
        **kwargs,
    ) -> VideoOutput:
        if self.rate_limiter:
            await self.rate_limiter.acquire()

        tmp_dir = Path(".working_dir/wan27_cache")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = str((tmp_dir / f"{int(time.time() * 1000)}.mp4").resolve())

        await asyncio.to_thread(
            self._generate_single_sync,
            prompt,
            reference_image_paths,
            tmp_path,
            **kwargs,
        )

        with open(tmp_path, "rb") as f:
            video_bytes = f.read()

        return VideoOutput(fmt="bytes", ext="mp4", data=video_bytes)