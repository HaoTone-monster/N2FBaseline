import sys
import os
import json

from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import os

class GenModel:
    def __init__(self, args, model_name, save_mode="video") -> None:
        self.save_mode = save_mode
        if model_name == "vc2":
            from models.VC2.vc2_predict import VideoCrafter
            self.predictor = VideoCrafter("vc2")
        elif model_name == "vc09":
            from models.VC09.vc09_predict import VideoCrafter09
            self.predictor = VideoCrafter09()
        elif model_name == "modelscope":
            from models.modelscope.modelscope_predict import ModelScope
            self.predictor = ModelScope()
        elif model_name == "latte1":
            from models.latte.latte_1_predict import Latte1
            self.predictor = Latte1()
        elif model_name == "SDXL-1":
            from models.SD.sd_predict import SDXL
            self.predictor = SDXL()
        elif model_name == "SD-21":
            from models.SD.sd_predict import SD21
            self.predictor = SD21()
        elif model_name == "SD-14":
            from models.SD.sd_predict import SD14
            self.predictor = SD14()
        elif model_name == "SD-3":
            from models.SD.sd_predict import SD3
            self.predictor = SD3()
        elif model_name == "ConsisID":
            from models.ConsisID.consisid_predict import ConsisID
            self.predictor = ConsisID(model_path="/storage/wuweijia/MovieGen/MovieDirector/MovieDirector/movie_agent/ckpts")
        elif model_name == "StoryDiffusion":
            from models.StoryDiffusion.storydiffusion import StoryDiffusion
        elif model_name == "OmniGen":
            from models.OmniGen.OmniGen import OminiGen_pipe
            self.predictor = OminiGen_pipe()
        elif model_name == "ROICtrl":
            from models.ROICtrl.ROICtrl import ROICtrl_pipe
            self.predictor = ROICtrl_pipe(args.pretrained_roictrl, args.roictrl_path)
        elif model_name in ["NanoBanana", "GeminiImage", "gemini-image"]:
            from models.GeminiImage.GeminiImage import GeminiImage_pipe
            self.predictor = GeminiImage_pipe(args)
        else:
            raise ValueError("This %s has not been implemented yet" % model_name)

    def predict(self, prompt, refer_image, character_box, save_path, size):
        self.predictor.predict(prompt, refer_image, character_box, save_path, size)
        return prompt, save_path

    def predict_batch(self, jobs, max_workers=4):
        """
        批量生成图片。
        jobs 格式：
        [
            {
                "prompt": "...",
                "character_phot_list": [...],
                "character_box": [...],
                "save_path": "...jpg",
                "size": (1024, 512),
            },
            ...
        ]

        说明：
        - 对 NanoBanana / NanoBanana2 这类 API 型图片生成，使用线程池并发
        - 对 ROICtrl / 本地显卡型生成，自动回退成串行，避免多线程抢 GPU
        """
        if not jobs:
            print("[GenModel] No image jobs to run.")
            return []

        # 只对 API 型模型启用并发
        api_like_models = {"NanoBanana", "NanoBanana2"}
        current_model = str(getattr(self, "sample_model", "") or "")

        def _run_one(job):
            prompt = job["prompt"]
            character_phot_list = job["character_phot_list"]
            character_box = job["character_box"]
            save_path = job["save_path"]
            size = job.get("size", (1024, 512))

            # 已有图片直接跳过
            if os.path.exists(save_path) and os.path.getsize(save_path) > 1024:
                print(f"[GenModel] Reuse existing image: {save_path}")
                return save_path

            self.predict(
                prompt=prompt,
                character_phot_list=character_phot_list,
                character_box=character_box,
                save_path=save_path,
                size=size,
            )
            return save_path

        # 非 API 模型：串行，避免本地 GPU 模型并发冲突
        if current_model not in api_like_models:
            print(f"[GenModel] {current_model} is treated as local/GPU model, run image jobs sequentially.")
            results = []
            for job in jobs:
                results.append(_run_one(job))
            return results

        # API 模型：并发
        results = [None] * len(jobs)
        worker_num = min(max_workers, len(jobs))
        print(f"[GenModel] Start batch image generation: total={len(jobs)}, workers={worker_num}")

        with ThreadPoolExecutor(max_workers=worker_num) as pool:
            future_map = {
                pool.submit(_run_one, job): idx
                for idx, job in enumerate(jobs)
            }

            for future in as_completed(future_map):
                idx = future_map[future]
                try:
                    results[idx] = future.result()
                    print(f"[GenModel] [{idx+1}/{len(jobs)}] image done")
                except Exception as e:
                    print(f"[GenModel] [{idx+1}/{len(jobs)}] image failed: {e}")
                    raise

        return results


class ToolBox:
    def __init__(self) -> None:
        pass

    def call(self, tool_name, video_pairs):
        method = getattr(self, tool_name, None)
        if callable(method):
            return method(video_pairs)
        raise AttributeError("'%s' object has no attribute '%s'" % (self.__class__.__name__, tool_name))

    def color_binding(self, image_pairs):
        sys.path.insert(0, "eval_tools/t2i_comp/BLIPvqa_eval")
        from eval_tools.t2i_comp.BLIPvqa_eval.BLIP_vqa_eval_agent import calculate_attribute_binding
        return calculate_attribute_binding(image_pairs)

    def shape_binding(self, image_pairs):
        sys.path.insert(0, "eval_tools/t2i_comp/BLIPvqa_eval")
        from eval_tools.t2i_comp.BLIPvqa_eval.BLIP_vqa_eval_agent import calculate_attribute_binding
        return calculate_attribute_binding(image_pairs)

    def texture_binding(self, image_pairs):
        sys.path.insert(0, "eval_tools/t2i_comp/BLIPvqa_eval")
        from eval_tools.t2i_comp.BLIPvqa_eval.BLIP_vqa_eval_agent import calculate_attribute_binding
        return calculate_attribute_binding(image_pairs)

    def non_spatial(self, image_pairs):
        sys.path.insert(0, "eval_tools/t2i_comp/CLIPScore_eval")
        from eval_tools.t2i_comp.CLIPScore_eval.CLIP_similarity_eval_agent import calculate_clip_score
        return calculate_clip_score(image_pairs)

    def overall_consistency(self, video_pairs):
        from eval_tools.vbench.overall_consistency import compute_overall_consistency
        return compute_overall_consistency(video_pairs)

    def aesthetic_quality(self, video_pairs):
        from eval_tools.vbench.aesthetic_quality import compute_aesthetic_quality
        return compute_aesthetic_quality(video_pairs)

    def appearance_style(self, video_pairs):
        from eval_tools.vbench.appearance_style import compute_appearance_style
        return compute_appearance_style(video_pairs)

    def background_consistency(self, video_pairs):
        from eval_tools.vbench.background_consistency import compute_background_consistency
        return compute_background_consistency(video_pairs)

    def color(self, video_pairs):
        from eval_tools.vbench.color import compute_color
        return compute_color(video_pairs)

    def dynamic_degree(self, video_pairs):
        from eval_tools.vbench.dynamic_degree import compute_dynamic_degree
        return compute_dynamic_degree(video_pairs)

    def human_action(self, video_pairs):
        from eval_tools.vbench.human_action import compute_human_action
        return compute_human_action(video_pairs)

    def imaging_quality(self, video_pairs):
        from eval_tools.vbench.imaging_quality import compute_imaging_quality
        return compute_imaging_quality(video_pairs)

    def motion_smoothness(self, video_pairs):
        from eval_tools.vbench.motion_smoothness import compute_motion_smoothness
        return compute_motion_smoothness(video_pairs)

    def multiple_objects(self, video_pairs):
        from eval_tools.vbench.multiple_objects import compute_multiple_objects
        return compute_multiple_objects(video_pairs)

    def object_class(self, video_pairs):
        from eval_tools.vbench.object_class import compute_object_class
        return compute_object_class(video_pairs)

    def scene(self, video_pairs):
        from eval_tools.vbench.scene import compute_scene
        return compute_scene(video_pairs)

    def spatial_relationship(self, video_pairs):
        from eval_tools.vbench.spatial_relationship import compute_spatial_relationship
        return compute_spatial_relationship(video_pairs)

    def subject_consistency(self, video_pairs):
        from eval_tools.vbench.subject_consistency import compute_subject_consistency
        return compute_subject_consistency(video_pairs)

    def temporal_style(self, video_pairs):
        from eval_tools.vbench.temporal_style import compute_temporal_style
        return compute_temporal_style(video_pairs)


class AudioGenModel:
    def __init__(self, model_name, photo_audio_path, characters_list) -> None:
        if model_name == "VALL-E":
            from models.VALLE.VALL_E import VALLE_pipe
            self.predictor = VALLE_pipe(photo_audio_path, characters_list)
        else:
            raise ValueError("This %s has not been implemented yet" % model_name)

    def predict(self, subtitle, save_path):
        self.predictor.predict(subtitle, save_path)
        return subtitle, save_path


class TalkingModel:
    def __init__(self, model_name) -> None:
        pass

    def predict(self, subtitle, save_path):
        pass

class Image2VideoModel:
    def __init__(self, args, Image2Video):
        if Image2Video == "SVD":
            from models.SVD.SVD import SVD_pipe
            self.predictor = SVD_pipe(args)

        elif Image2Video == "LTX23":
            from models.LTX23.LTX23 import LTX23_pipe
            self.predictor = LTX23_pipe(args)

        elif Image2Video == "WAN27":
            from models.WAN27.WAN27 import WAN27_pipe
            self.predictor = WAN27_pipe(args)

        elif Image2Video == "HunyuanVideo_I2V":
            from models.HunyuanVideo_I2V.HunyuanVideo_I2V import HunyuanVideo_I2V_pipe
            self.predictor = HunyuanVideo_I2V_pipe(args)

        else:
            raise ValueError(f"Unsupported Image2Video model: {Image2Video}")

    def predict(self, prompt, image_path, video_save_path, size=(576, 320)):
        return self.predictor.predict(prompt, image_path, video_save_path, size=size)

    def predict_batch(self, jobs):
        """
        jobs:
        [
            {
                "prompt": "...",
                "image_path": "...jpg",
                "video_save_path": "...mp4",
            },
            ...
        ]
        """
        if hasattr(self.predictor, "predict_batch"):
            return self.predictor.predict_batch(jobs)

        # 非 WAN27 等不支持批量接口时，自动顺序回退
        results = []
        for job in jobs:
            result = self.predict(
                prompt=job["prompt"],
                image_path=job["image_path"],
                video_save_path=job["video_save_path"],
                size=job.get("size", (576, 320)),
            )
            results.append(result)
        return results



# class Image2VideoModel:
#     def __init__(self, args, model_name) -> None:
#         if model_name == "CogVideoX":
#             from models.CogVideoX.CogVideoX import CogVideoX_pipe
#             self.predictor = CogVideoX_pipe()
#         elif model_name == "SVD":
#             from models.SVD.svd import SVD_pipe
#             self.predictor = SVD_pipe(args)
#         elif model_name == "I2Vgen":
#             from models.I2Vgen.I2Vgen import I2Vgen_pipe
#             self.predictor = I2Vgen_pipe()
#         elif model_name == "HunyuanVideo_I2V":
#             from models.HunyuanVideo_I2V.HunyuanVideo_I2V import HunyuanVideo_I2V_pipe
#             self.predictor = HunyuanVideo_I2V_pipe(args)
#         elif model_name == "LTX23":
#             from models.LTX23.LTX23 import LTX23_pipe
#             self.predictor = LTX23_pipe(args)
#         elif model_name == "WAN27":
#             from models.WAN27.WAN27 import WAN27_pipe
#             self.predictor = WAN27_pipe(args)
#         else:
#             raise ValueError("This %s has not been implemented yet" % model_name)

#     def predict(self, prompt, image_path, video_save_path, size):
#         self.predictor.predict(prompt, image_path, video_save_path, size)
#         return image_path


class ToolCalling:
    def __init__(self, args, sample_model, audio_model, talk_model, Image2Video, photo_audio_path, characters_list, save_mode):
        self.args = args
        self.gen = GenModel(args, sample_model, save_mode)
        self.audio_gen = AudioGenModel(audio_model, photo_audio_path, characters_list)
        self.talk_gen = TalkingModel(talk_model)
        self.image2video = Image2VideoModel(args, Image2Video)
        self.eval_tools = ToolBox()

    def sample(self, prompt, refer_path, character_box, subtitle, save_path, size=(1024, 512), skip_existing=True):
        video_save_path = save_path.replace(".jpg", ".mp4")

        if skip_existing and os.path.exists(video_save_path):
            print("Skip existing mp4:", video_save_path)
            return

        if skip_existing and os.path.exists(save_path):
            print("Skip existing image, reuse jpg:", save_path)
        else:
            prompt, content = self.gen.predict(prompt, refer_path, character_box, save_path, size)

        if not os.path.exists(save_path):
            raise FileNotFoundError("Image for I2V not found: {}".format(save_path))

        self.image2video.predict(prompt, save_path, video_save_path, size)

    def eval(self, tool_name, video_pairs):
        return self.eval_tools.call(tool_name, video_pairs)



def save_json(content, file_path):
    with open(file_path, 'w') as json_file:
        json.dump(content, json_file, indent=4)
