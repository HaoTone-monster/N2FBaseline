import os
import time
import logging
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional, Dict, Any
from pathlib import Path

logger = logging.getLogger(__name__)

_DEFAULT_API_KEY = ""
_DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com"
_CREATE_ENDPOINT = "/api/v1/services/aigc/video-generation/video-synthesis"
_QUERY_ENDPOINT = "/api/v1/tasks/{task_id}"
_UPLOAD_POLICY_URL = "https://dashscope.aliyuncs.com/api/v1/uploads"

_DEFAULT_MODEL = "wan2.7-r2v"
_DEFAULT_RESOLUTION = "1080P"
_DEFAULT_WATERMARK = False
_DEFAULT_PROMPT_EXTEND = False

_POLL_INTERVAL_SEC = 10
_POLL_TIMEOUT_SEC = 1800
_MAX_WORKERS = 4
_DOWNLOAD_TIMEOUT = 1800
_DOWNLOAD_CHUNK = 1 << 20  # 1MB


class WanR2VClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = _DEFAULT_MODEL,
        resolution: str = _DEFAULT_RESOLUTION,
        watermark: bool = _DEFAULT_WATERMARK,
        prompt_extend: bool = _DEFAULT_PROMPT_EXTEND,
        poll_interval: int = _POLL_INTERVAL_SEC,
        poll_timeout: int = _POLL_TIMEOUT_SEC,
        max_workers: int = _MAX_WORKERS,
    ):
        self.api_key = api_key or os.environ.get("DASHSCOPE_API_KEY", _DEFAULT_API_KEY)
        self.base_url = (base_url or os.environ.get("DASHSCOPE_BASE_URL", _DEFAULT_BASE_URL)).rstrip("/")
        self.model = model
        self.resolution = resolution
        self.watermark = watermark
        self.prompt_extend = prompt_extend
        self.poll_interval = poll_interval
        self.poll_timeout = poll_timeout
        self.max_workers = max_workers

        if not self.api_key:
            raise ValueError(
                "未找到 API Key，请设置环境变量 DASHSCOPE_API_KEY 或在构造时传入 api_key 参数。"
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

        logger.info(
            f"[WanR2VClient] init done model={self.model} resolution={self.resolution} "
            f"base_url={self.base_url} max_workers={self.max_workers}"
        )

    def generate_single(
        self,
        prompt: str,
        save_path: str,
        duration: int = 5,
        reference_videos: Optional[List[str]] = None,
        reference_images: Optional[List[str]] = None,
        first_frame_url: Optional[str] = None,
        reference_voices: Optional[List[str]] = None,
        negative_prompt: Optional[str] = None,
        seed: Optional[int] = None,
        resolution: Optional[str] = None,
        **kwargs,
    ) -> Optional[str]:
        logger.info(f"[generate_single] start save_path={Path(save_path).name}")
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

        reference_videos = self._ensure_urls(reference_videos)
        reference_images = self._ensure_urls(reference_images)
        first_frame_url = self._ensure_single_url(first_frame_url)
        reference_voices = self._ensure_voice_urls(reference_voices)

        create_result = self._create_task(
            prompt=prompt,
            duration=duration,
            reference_videos=reference_videos,
            reference_images=reference_images,
            first_frame_url=first_frame_url,
            reference_voices=reference_voices,
            negative_prompt=negative_prompt,
            seed=seed,
            resolution=resolution or self.resolution,
        )
        task_id = create_result.get("task_id")
        if not task_id:
            logger.error("[generate_single] 创建任务失败")
            return None

        logger.info(f"[generate_single] task created task_id={task_id}")

        video_url = self._poll_task(task_id, task_name=Path(save_path).name)
        if not video_url:
            logger.error(f"[generate_single] 任务失败或超时 task_id={task_id}")
            return None

        ok = self._download_video(video_url, save_path)
        if not ok:
            logger.error(f"[generate_single] 下载失败 url={video_url}")
            return None

        logger.info(f"[generate_single] done {save_path}")
        return save_path

    def batch_generate(self, jobs: List[dict]) -> List[dict]:
        if not jobs:
            logger.warning("[batch_generate] 任务列表为空，跳过")
            print("[WAN27] No batch jobs.")
            return []

        total = len(jobs)
        print(f"\n[WAN27] Batch start: total={total}, workers={self.max_workers}")
        task_records = self._submit_all_tasks(jobs)
        self._poll_and_download_all(task_records)

        success = sum(1 for r in task_records if r.get("status") == "downloaded")
        failed = total - success
        print(f"[WAN27] Batch finished: success={success}, failed={failed}\n")
        return task_records

    def _get_upload_policy(self) -> dict:
        resp = requests.get(
            _UPLOAD_POLICY_URL,
            headers={"Authorization": f"Bearer {self.api_key}"},
            params={"action": "getPolicy", "model": self.model},
            timeout=30,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"获取上传凭证失败 status={resp.status_code} body={resp.text}")
        data = resp.json().get("data")
        if not data:
            raise RuntimeError(f"上传凭证响应格式异常：{resp.json()}")
        return data

    def _upload_local_file(self, local_path: str) -> str:
        abs_path = os.path.abspath(local_path)

        if abs_path in self._upload_cache:
            return self._upload_cache[abs_path]

        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"本地文件不存在：{abs_path}")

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
            raise RuntimeError(f"上传文件失败 status={resp.status_code} body={resp.text[:300]}")

        oss_url = f"oss://{key}"
        self._upload_cache[abs_path] = oss_url
        return oss_url

    def _is_local_path(self, url: str) -> bool:
        if not url:
            return False
        return not url.startswith(("http://", "https://", "oss://"))

    def _ensure_single_url(self, url: Optional[str]) -> Optional[str]:
        if not url:
            return None
        if self._is_local_path(url):
            try:
                return self._upload_local_file(url)
            except Exception as e:
                logger.error(f"[ensure_single_url] 上传失败: {e}", exc_info=True)
                return None
        return url

    def _ensure_urls(self, urls: Optional[List[str]]) -> Optional[List[str]]:
        if not urls:
            return None
        result = []
        for url in urls:
            converted = self._ensure_single_url(url)
            if converted:
                result.append(converted)
        return result if result else None

    def _ensure_voice_urls(self, voices: Optional[List[Optional[str]]]) -> Optional[List[Optional[str]]]:
        if not voices:
            return None

        result: List[Optional[str]] = []
        for url in voices:
            if url is None:
                result.append(None)
            else:
                converted = self._ensure_single_url(url)
                result.append(converted)

        if all(v is None for v in result):
            return None
        return result

    def _build_media_array(
        self,
        reference_videos: Optional[List[str]],
        reference_images: Optional[List[str]],
        first_frame_url: Optional[str],
        reference_voices: Optional[List[Optional[str]]],
    ) -> List[dict]:
        media = []

        for url in (reference_videos or []):
            media.append({"type": "reference_video", "url": url})

        voices = reference_voices or []
        images = reference_images or []

        for i, image_url in enumerate(images):
            item: Dict[str, Any] = {
                "type": "reference_image",
                "url": image_url,
            }
            if i < len(voices) and voices[i] is not None:
                item["reference_voice"] = voices[i]
            media.append(item)

        if first_frame_url:
            media.append({"type": "first_frame", "url": first_frame_url})

        return media

    def _create_task(
        self,
        prompt: str,
        duration: int,
        reference_videos: Optional[List[str]],
        reference_images: Optional[List[str]],
        first_frame_url: Optional[str],
        reference_voices: Optional[List[str]],
        negative_prompt: Optional[str],
        seed: Optional[int],
        resolution: str,
    ) -> Dict[str, Any]:
        media = self._build_media_array(
            reference_videos=reference_videos,
            reference_images=reference_images,
            first_frame_url=first_frame_url,
            reference_voices=reference_voices,
        )

        if not media:
            logger.error("[create_task] media 为空")
            return {"task_id": None, "status": "create_failed", "error_code": "EmptyMedia", "error_message": "media is empty"}

        input_payload: Dict[str, Any] = {"prompt": prompt, "media": media}
        if negative_prompt:
            input_payload["negative_prompt"] = negative_prompt

        parameters: Dict[str, Any] = {
            "resolution": resolution,
            "duration": duration,
            "prompt_extend": self.prompt_extend,
            "watermark": self.watermark,
        }
        if seed is not None:
            parameters["seed"] = seed

        payload = {"model": self.model, "input": input_payload, "parameters": parameters}
        url = self.base_url + _CREATE_ENDPOINT

        try:
            resp = self._session.post(url, json=payload, timeout=180)

            if resp.status_code != 200:
                error_code = None
                error_message = resp.text[:300]
                try:
                    error_json = resp.json()
                    error_code = error_json.get("code")
                    error_message = error_json.get("message", error_message)
                except Exception:
                    pass

                logger.error(f"[create_task] 请求失败 status={resp.status_code} body={resp.text[:300]}")
                return {
                    "task_id": None,
                    "status": "inspection_failed" if error_code == "DataInspectionFailed" else "create_failed",
                    "error_code": error_code,
                    "error_message": error_message,
                }

            data = resp.json()

            if "code" in data and data["code"]:
                logger.error(f"[create_task] 业务错误 code={data['code']} message={data.get('message')}")
                return {
                    "task_id": None,
                    "status": "inspection_failed" if data["code"] == "DataInspectionFailed" else "create_failed",
                    "error_code": data["code"],
                    "error_message": data.get("message"),
                }

            task_id = data.get("output", {}).get("task_id")
            if not task_id:
                logger.error(f"[create_task] 响应里没有 task_id: {data}")
                return {"task_id": None, "status": "create_failed", "error_code": "MissingTaskId", "error_message": "response has no task_id"}

            return {"task_id": task_id, "status": "submitted", "error_code": None, "error_message": None}

        except requests.RequestException as e:
            logger.error(f"[create_task] 网络异常: {e}", exc_info=True)
            return {"task_id": None, "status": "create_failed", "error_code": "RequestException", "error_message": str(e)}

    def _poll_task(self, task_id: str, task_name: str = "") -> Optional[str]:
        url = self.base_url + _QUERY_ENDPOINT.format(task_id=task_id)
        deadline = time.time() + self.poll_timeout
        round_idx = 0

        while time.time() < deadline:
            round_idx += 1
            try:
                resp = self._query_session.get(url, timeout=60)

                if resp.status_code != 200:
                    print(f"[WAN27][poll] {task_name or task_id} query status={resp.status_code}, retry later")
                    time.sleep(self.poll_interval)
                    continue

                data = resp.json()
                output = data.get("output", {})
                task_status = output.get("task_status", "UNKNOWN")

                print(f"[WAN27][poll] {task_name or task_id} round={round_idx} status={task_status}")

                if task_status == "SUCCEEDED":
                    video_url = output.get("video_url")
                    if video_url:
                        return video_url
                    logger.error(f"[poll] SUCCEEDED 但没有 video_url: {output}")
                    return None

                if task_status == "FAILED":
                    logger.error(f"[poll] FAILED task_id={task_id} code={output.get('code')} message={output.get('message')}")
                    return None

                if task_status in ("CANCELED", "UNKNOWN"):
                    logger.error(f"[poll] 任务异常结束 status={task_status} task_id={task_id}")
                    return None

            except requests.RequestException as e:
                logger.warning(f"[poll] 网络异常（将重试）: {e}")

            time.sleep(self.poll_interval)

        logger.error(f"[poll] 超时 task_id={task_id}")
        return None

    def _download_video(self, video_url: str, save_path: str) -> bool:
        try:
            headers = {}
            if video_url.startswith("oss://"):
                headers["Authorization"] = f"Bearer {self.api_key}"
                headers["X-DashScope-OssResourceResolve"] = "enable"

            resp = requests.get(video_url, headers=headers, stream=True, timeout=_DOWNLOAD_TIMEOUT)
            if resp.status_code != 200:
                logger.error(f"[download] 下载失败 status={resp.status_code} url={video_url[:60]}")
                return False

            downloaded = 0
            with open(save_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=_DOWNLOAD_CHUNK):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)

            if downloaded <= 1024:
                logger.error(f"[download] 文件太小，疑似无效视频: {save_path}")
                return False

            print(f"[WAN27][download] done -> {save_path}")
            return True

        except Exception as e:
            logger.error(f"[download] 下载异常: {e}", exc_info=True)
            if os.path.exists(save_path):
                os.remove(save_path)
            return False

    def _submit_single_task(self, job: dict) -> dict:
        reference_videos = self._ensure_urls(job.get("reference_videos"))
        reference_images = self._ensure_urls(job.get("reference_images"))
        first_frame_url = self._ensure_single_url(job.get("first_frame_url"))
        reference_voices = self._ensure_voice_urls(job.get("reference_voices"))

        create_result = self._create_task(
            prompt=job["prompt"],
            duration=job.get("duration", 5),
            reference_videos=reference_videos,
            reference_images=reference_images,
            first_frame_url=first_frame_url,
            reference_voices=reference_voices,
            negative_prompt=job.get("negative_prompt"),
            seed=job.get("seed"),
            resolution=job.get("resolution") or self.resolution,
        )

        return {
            "task_id": create_result.get("task_id"),
            "save_path": job["save_path"],
            "job_index": job.get("_job_index", -1),
            "status": create_result.get("status"),
            "error_code": create_result.get("error_code"),
            "error_message": create_result.get("error_message"),
        }

    def _submit_all_tasks(self, jobs: List[dict]) -> List[dict]:
        indexed_jobs = [{**job, "_job_index": i} for i, job in enumerate(jobs)]
        records: List[dict] = [None] * len(indexed_jobs)  # type: ignore

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            future_map = {pool.submit(self._submit_single_task, job): job["_job_index"] for job in indexed_jobs}
            for future in as_completed(future_map):
                idx = future_map[future]
                try:
                    record = future.result()
                    records[idx] = record
                    status = record.get("status")
                    if status == "submitted":
                        print(f"[WAN27][submit] [{idx+1}/{len(jobs)}] submitted -> {Path(record['save_path']).name}")
                    else:
                        print(
                            f"[WAN27][submit] [{idx+1}/{len(jobs)}] failed -> {Path(record['save_path']).name} "
                            f"status={status} code={record.get('error_code')} msg={record.get('error_message')}"
                        )
                except Exception as e:
                    logger.error(f"[submit] [{idx+1}/{len(jobs)}] 提交异常: {e}", exc_info=True)
                    records[idx] = {
                        "task_id": None,
                        "save_path": indexed_jobs[idx]["save_path"],
                        "job_index": idx,
                        "status": "create_failed",
                        "error_code": "SubmitException",
                        "error_message": str(e),
                    }

        return records

    def _poll_and_download_single(self, record: dict) -> None:
        task_id = record["task_id"]
        save_path = record["save_path"]
        idx = record.get("job_index", -1)

        if not task_id:
            logger.warning(f"[poll_dl] [{idx}] task_id 为空，跳过")
            return

        video_url = self._poll_task(task_id, task_name=Path(save_path).name)
        if not video_url:
            logger.error(f"[poll_dl] [{idx}] 轮询失败 task_id={task_id}")
            record["status"] = "poll_failed"
            return

        ok = self._download_video(video_url, save_path)
        if ok:
            logger.info(f"[poll_dl] [{idx}] ✅ 完成 {Path(save_path).name}")
            record["status"] = "downloaded"
        else:
            logger.error(f"[poll_dl] [{idx}] ❌ 下载失败 {Path(save_path).name}")
            record["status"] = "download_failed"

    def _poll_and_download_all(self, records: List[dict]) -> None:
        valid_records = [r for r in records if r and r.get("task_id")]
        if not valid_records:
            print("[WAN27][poll_all] 没有有效任务可轮询")
            return

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {pool.submit(self._poll_and_download_single, record): record for record in valid_records}
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    record = futures[future]
                    logger.error(f"[poll_all] 任务异常 task_id={record.get('task_id')} error={e}", exc_info=True)

    def clear_upload_cache(self) -> None:
        count = len(self._upload_cache)
        self._upload_cache.clear()
        logger.info(f"[WanR2VClient] 已清空上传缓存（共 {count} 条）")
