import os
import json
import time
import threading
from pathlib import Path
from typing import List, Dict

from aliyunsdkcore.client import AcsClient
from aliyunsdkcore.request import CommonRequest
import nls

from mm_story_agent.base import register_tool

class CosyVoiceSynthesizer:

    def __init__(self) -> None:
        self.access_key_id = os.environ.get("ALIYUN_ACCESS_KEY_ID")
        self.access_key_secret = os.environ.get("ALIYUN_ACCESS_KEY_SECRET")
        self.app_key = os.environ.get("ALIYUN_APP_KEY")
        self.setup_token()

    def setup_token(self):
        client = AcsClient(self.access_key_id, self.access_key_secret, "cn-shanghai")
        request = CommonRequest()
        request.set_method("POST")
        request.set_domain("nls-meta.cn-shanghai.aliyuncs.com")
        request.set_version("2019-02-28")
        request.set_action_name("CreateToken")

        try:
            response = client.do_action_with_exception(request)
            jss = json.loads(response)
            if "Token" in jss and "Id" in jss["Token"]:
                self.token = jss["Token"]["Id"]
            else:
                raise RuntimeError(f"CreateToken 返回异常: {jss}")
        except Exception as e:
            import traceback
            raise RuntimeError(
                f"Request token failed with error: {e}, detail: {traceback.format_exc()}"
            )

    def call(self, save_file, transcript, voice="longyuan", sample_rate=16000):
        save_file = Path(save_file)
        save_file.parent.mkdir(parents=True, exist_ok=True)

        writer = open(save_file, "wb")
        return_data = b""
        error_holder = {"error": None}
        closed_event = threading.Event()

        def write_data(data, *args):
            nonlocal return_data
            return_data += data
            if writer is not None and not writer.closed:
                writer.write(data)

        def on_error(error, *args):
            error_holder["error"] = RuntimeError(f"Synthesizing speech failed with error: {error}")
            closed_event.set()

        def on_close(*args):
            if writer is not None and not writer.closed:
                writer.close()
            closed_event.set()

        sdk = nls.NlsStreamInputTtsSynthesizer(
            url="wss://nls-gateway-cn-beijing.aliyuncs.com/ws/v1",
            token=self.token,
            appkey=self.app_key,
            on_data=write_data,
            on_error=on_error,
            on_close=on_close,
        )

        try:
            sdk.startStreamInputTts(voice=voice, sample_rate=sample_rate, aformat="wav")

            # 可以按块发，避免一次性过猛
            text = transcript.strip()
            if not text:
                return b""

            sdk.sendStreamInputTts(text)
            time.sleep(0.1)

            try:
                sdk.stopStreamInputTts()
            except BrokenPipeError:
                # 如果连接已经被服务端关掉，不再二次报错
                pass
            except Exception as e:
                if error_holder["error"] is None:
                    error_holder["error"] = e

            # 等回调把尾部数据收完
            closed_event.wait(timeout=10)

            if error_holder["error"] is not None:
                raise error_holder["error"]

            return return_data

        finally:
            if writer is not None and not writer.closed:
                writer.close()


@register_tool("cosyvoice_tts")
class CosyVoiceAgent:
    def __init__(self, cfg) -> None:
        self.cfg = cfg

    def call(self, params):
        pages = params["pages"]
        save_path = Path(params["save_path"])
        save_path.mkdir(parents=True, exist_ok=True)

        generation_agent = CosyVoiceSynthesizer()

        for idx, page in enumerate(pages):
            generation_agent.call(
                save_file=save_path / f"p{idx + 1}.wav",
                transcript=page,
                voice=params.get("voice", "longyuan"),
                sample_rate=self.cfg.get("sample_rate", 16000),
            )

        return {"modality": "speech"}