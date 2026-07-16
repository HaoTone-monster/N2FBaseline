import argparse
import json
import os
from pathlib import Path

import yaml
from moviepy.editor import VideoFileClip, concatenate_videoclips

from base_agent import BaseAgent
from system_prompts import sys_prompts
from tools import ToolCalling, save_json


def parse_args():
    parser = argparse.ArgumentParser(description="MovieAgent")

    parser.add_argument("--script_path", type=str, required=True, help="path to the script json")
    parser.add_argument("--character_photo_path", type=str, required=True, help="path to character photo directory")
    parser.add_argument(
        "--LLM",
        type=str,
        required=False,
        default="gemini-3.1-pro-preview",
        help="model: gpt4-o | deepseek-r1 | deepseek-v3 | gemini-3.1-pro-preview",
    )
    parser.add_argument("--gen_model", type=str, required=False, help="model: ROICtrl | StoryDiffusion")
    parser.add_argument("--audio_model", type=str, required=False, help="audio model")
    parser.add_argument("--talk_model", type=str, required=False, help="talk model")
    parser.add_argument("--Image2Video", type=str, required=False, help="model: SVD | I2Vgen | CogVideoX")

    args = parser.parse_args()

    if args.gen_model:
        config = load_config(args.gen_model)
        for key, value in config.items():
            if not getattr(args, key, None):
                setattr(args, key, value)

    if args.Image2Video:
        config = load_config(args.Image2Video)
        for key, value in config.items():
            if not getattr(args, key, None):
                setattr(args, key, value)

    return args


def load_config(model_name):
    config_path = Path(f"configs/{model_name}.json")

    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            if config_path.suffix == ".json":
                return json.load(f)
            elif config_path.suffix in [".yaml", ".yml"]:
                return yaml.safe_load(f)
    return {}


class ScriptBreakAgent:
    def __init__(
        self,
        args,
        sample_model="sdxl-1",
        audio_model="VALL-E",
        talk_model="Hallo2",
        Image2Video="CogVideoX",
        script_path="",
        character_photo_path="",
        save_mode="img",
    ):
        self.args = args
        self.sample_model = sample_model
        self.audio_model = audio_model
        self.talk_model = talk_model
        self.Image2Video = Image2Video
        self.script_path = script_path
        self.character_photo_path = character_photo_path
        self.characters_list = []
        self.movie_name = script_path.split("/")[-1].replace(".json", "")
        self.save_mode = save_mode

        self.update_info()
        self.init_agent()
        self.init_videogen()

    def init_videogen(self):
        movie_script, characters_list = self.extract_characters_from_json(self.script_path, 40)
        self.tools = ToolCalling(
            self.args,
            sample_model=self.sample_model,
            audio_model=self.audio_model,
            talk_model=self.talk_model,
            Image2Video=self.Image2Video,
            photo_audio_path=self.character_photo_path,
            characters_list=characters_list,
            save_mode=self.save_mode,
        )

    def init_agent(self):
        self.screenwriter_agent = BaseAgent(
            self.args.LLM,
            system_prompt=sys_prompts["screenwriterCoT-sys"],
            use_history=False,
            temp=0.7,
        )
        self.sceneplanning_agent = BaseAgent(
            self.args.LLM,
            system_prompt=sys_prompts["ScenePlanningCoT-sys"],
            use_history=False,
            temp=0.7,
        )
        self.shotplotcreate_agent = BaseAgent(
            self.args.LLM,
            system_prompt=sys_prompts["ShotPlotCreateCoT-sys"],
            use_history=False,
            temp=0.7,
        )

    def build_dialogue_prompt(self, subtitle: dict) -> str:
        """
        把 Subtitles 字段转换成更适合画面生成的视频表演提示词。
        subtitle 预期格式类似：
            {
                "Amy": "真的是你？",
                "The Young Man": "是我。"
            }
        """
        if not subtitle:
            return ""

        parts = []
        for speaker, line in subtitle.items():
            line = str(line).strip()
            speaker = str(speaker).strip()
            if not line:
                continue

            parts.append(
                f'{speaker} is speaking the line "{line}" with natural lip movement, '
                f'clear mouth opening while talking, expressive face, and believable acting'
            )

        if not parts:
            return ""

        joined = ". ".join(parts)
        return (
            "Dialogue performance: "
            + joined
            + ". Characters are visibly talking, with synchronized speaking actions, "
            "turn-taking conversation, expressive mouth movement, natural facial performance, "
            "and no stiff silent pose."
        )


    def update_info(self):
        folder_name = self.script_path.split("/")[-2]
        self.save_path = f"./output/new/{folder_name}"

        llm_name = self.args.LLM or "unknown_llm"
        gen_name = self.sample_model or self.args.gen_model or "unknown_gen"
        i2v_name = self.args.Image2Video or self.Image2Video or "unknown_i2v"
        model_config = f"{llm_name}_{gen_name}_{i2v_name}"
        self.video_save_path = os.path.join(self.save_path, model_config, "video")

        self.sub_script_path = os.path.join(self.save_path, model_config, "Step_1_script_results.json")
        self.scene_path = os.path.join(self.save_path, model_config, "Step_2_scene_results.json")
        self.shot_path = os.path.join(self.save_path, model_config, "Step_3_shot_results.json")

        os.makedirs(self.save_path, exist_ok=True)
        os.makedirs(self.video_save_path, exist_ok=True)

    def read_json(self, file_path):
        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)
        return data

    def extract_characters_from_json(self, file_path, n):
        data = self.read_json(file_path)
        movie_script = data["MovieScript"]
        characters = data["Character"]
        selected_characters = characters[:n]
        self.characters_list = selected_characters
        return movie_script, selected_characters

    def ScriptBreak(self, all_chat=[]):
        movie_script, characters_list = self.extract_characters_from_json(self.script_path, 40)
        characters_list = str(characters_list)

        query = f"""
                Script Synopsis: {movie_script}
                Character: {characters_list}
                """

        task_response = self.screenwriter_agent(query, parse=True)
        save_json(task_response, self.sub_script_path)

    def ScenePlanning(self):
        data = self.read_json(self.sub_script_path)
        data_scene = data

        character_relationships = data["Relationships"]
        sub_script_list = data["Sub-Script"]

        for sub_script_name in sub_script_list:
            sub_script = sub_script_list[sub_script_name]["Plot"]
            query = f"""
                        Given the following inputs:
                        - Script Synopsis: "{sub_script}"
                        - Character Relationships: {character_relationships}
                        """
            task_response = self.sceneplanning_agent(query, parse=True)
            data_scene["Sub-Script"][sub_script_name]["Scene Annotation"] = task_response
            save_json(data_scene, self.scene_path)

    def ShotPlotCreate(self):
        data = self.read_json(self.scene_path)
        data_scene = data

        sub_script_list = data["Sub-Script"]

        for sub_script_name in sub_script_list:
            scene_list = sub_script_list[sub_script_name]["Scene Annotation"]["Scene"]
            for scene_name in scene_list:
                scene_details = scene_list[scene_name]
                query = f"""
                            Given the following Scene Details:
                            - Involving Characters: "{scene_details['Involving Characters']}"
                            - Plot: "{scene_details['Plot']}"
                            - Scene Description: "{scene_details['Scene Description']}"
                            - Emotional Tone: "{scene_details['Emotional Tone']}"
                            - Key Props: {scene_details['Key Props']}
                            - Cinematography Notes: "{scene_details['Cinematography Notes']}"
                            """

                task_response = self.shotplotcreate_agent(query, parse=True)
                data_scene["Sub-Script"][sub_script_name]["Scene Annotation"]["Scene"][scene_name][
                    "Shot Annotation"
                ] = task_response
                save_json(data_scene, self.shot_path)

    # 批量生成图片和视频
    # def VideoAudioGen(self):
    #     data = self.read_json(self.shot_path)
    #     sub_script_list = data["Sub-Script"]

    #     # ------------------------------------------------------------
    #     # Stage 0: 收集所有 shot 信息
    #     # ------------------------------------------------------------
    #     all_shots = []

    #     for _, sub_script_name in enumerate(sub_script_list):
    #         scene_list = sub_script_list[sub_script_name]["Scene Annotation"]["Scene"]

    #         for scene_name in scene_list:
    #             scene_data = scene_list[scene_name]

    #             if "Shot Annotation" not in scene_data:
    #                 print(f"Skip scene without Shot Annotation: {sub_script_name} | {scene_name}")
    #                 continue

    #             if "Shot" not in scene_data["Shot Annotation"]:
    #                 print(f"Skip scene without Shot list: {sub_script_name} | {scene_name}")
    #                 continue

    #             shot_lists = scene_data["Shot Annotation"]["Shot"]

    #             for shot_name in shot_lists:
    #                 shot_info = shot_lists[shot_name]

    #                 style_prompt = (
    #                     "animated feature film, high-quality animation movie, "
    #                     "consistent character design, cinematic composition, "
    #                     "expressive acting, clean line art, soft shading, "
    #                     "detailed background painting, smooth motion, "
    #                     "visually coherent across shots. "
    #                     "Do not add any text overlays or subtitles in the video. "
    #                 )

    #                 if self.sample_model == "ROICtrl":
    #                     base_plot = shot_info["Coarse Plot"]
    #                 else:
    #                     base_plot = shot_info["Plot/Visual Description"]

    #                 character_list = shot_info["Involving Characters"]
    #                 subtitle = shot_info["Subtitles"]

    #                 dialogue_prompt = self.build_dialogue_prompt(subtitle)
    #                 if dialogue_prompt:
    #                     plot = f"{base_plot}. {dialogue_prompt}. Style: {style_prompt}"
    #                 else:
    #                     plot = f"{base_plot}. Style: {style_prompt}"

    #                 character_phot_list = [
    #                     os.path.join(self.character_photo_path, i.replace(" ", "_"), "best.png")
    #                     for i in character_list
    #                 ]

    #                 save_path = os.path.join(
    #                     self.video_save_path,
    #                     sub_script_name + "|" + scene_name + "|" + shot_name + ".jpg",
    #                 )
    #                 save_path = save_path.replace(" ", "_")
    #                 video_path = save_path.replace(".jpg", ".mp4")

    #                 all_shots.append({
    #                     "sub_script_name": sub_script_name,
    #                     "scene_name": scene_name,
    #                     "shot_name": shot_name,
    #                     "plot": plot,
    #                     "character_phot_list": character_phot_list,
    #                     "character_box": character_list,
    #                     "subtitle": subtitle,
    #                     "save_path": save_path,
    #                     "video_path": video_path,
    #                     "size": (1024, 512),
    #                 })

    #     print(f"\n[Stage 0] Total collected shots: {len(all_shots)}")

    #     # ------------------------------------------------------------
    #     # Stage 1: 批量生成所有图片
    #     # ------------------------------------------------------------
    #     image_jobs = []
    #     for shot in all_shots:
    #         image_jobs.append({
    #             "prompt": shot["plot"],
    #             "character_phot_list": shot["character_phot_list"],
    #             "character_box": shot["character_box"],
    #             "save_path": shot["save_path"],
    #             "size": shot["size"],
    #         })

    #     print(f"\n[Stage 1] Pending image jobs: {len(image_jobs)}")
    #     if image_jobs:
    #         # 这里调用批量图片接口
    #         self.tools.gen.predict_batch(image_jobs, max_workers=4)

    #     # ------------------------------------------------------------
    #     # Stage 2: 批量生成所有视频
    #     # ------------------------------------------------------------
    #     print("\n[Stage 2] Batch generating videos...\n")

    #     video_jobs = []
    #     for shot in all_shots:
    #         if os.path.exists(shot["video_path"]) and os.path.getsize(shot["video_path"]) > 1024:
    #             print(f"Skip existing video: {shot['video_path']}")
    #             continue

    #         video_jobs.append({
    #             "prompt": shot["plot"],
    #             "image_path": shot["save_path"],
    #             "video_save_path": shot["video_path"],
    #             "size": shot["size"],
    #         })

    #     print(f"\n[Stage 2] Pending video jobs: {len(video_jobs)}")

    #     if not video_jobs:
    #         print("[Stage 2] No new videos need to be generated.")
    #         return

    #     self.tools.image2video.predict_batch(video_jobs)
    #     print("\n[Stage 2] Video generation done.\n")

    # 串行生成图片，批量生成视频
    def VideoAudioGen(self):
        data = self.read_json(self.shot_path)
        sub_script_list = data["Sub-Script"]

        # ------------------------------------------------------------
        # Pass 0: 先把所有 shot 信息收集出来
        # ------------------------------------------------------------
        all_shots = []

        for _, sub_script_name in enumerate(sub_script_list):
            scene_list = sub_script_list[sub_script_name]["Scene Annotation"]["Scene"]

            for scene_name in scene_list:
                scene_data = scene_list[scene_name]

                # 关键防护：有些 scene 可能没有 Shot Annotation，直接跳过
                if "Shot Annotation" not in scene_data:
                    print(f"Skip scene without Shot Annotation: {sub_script_name} | {scene_name}")
                    continue

                if "Shot" not in scene_data["Shot Annotation"]:
                    print(f"Skip scene without Shot list: {sub_script_name} | {scene_name}")
                    continue

                shot_lists = scene_data["Shot Annotation"]["Shot"]

                for shot_name in shot_lists:
                    shot_info = shot_lists[shot_name]

                    style_prompt = (
                        "animated feature film, high-quality animation movie, "
                        "consistent character design, cinematic composition, "
                        "expressive acting, clean line art, soft shading, "
                        "detailed background painting, smooth motion, "
                        "visually coherent across shots. "
                        "Do not add any text overlays or subtitles in the video. "
                    )

                    if self.sample_model == "ROICtrl":
                        base_plot = shot_info["Coarse Plot"]
                    else:
                        base_plot = shot_info["Plot/Visual Description"]

                    character_list = shot_info["Involving Characters"]
                    subtitle = shot_info["Subtitles"]

                    dialogue_prompt = self.build_dialogue_prompt(subtitle)
                    if dialogue_prompt:
                        plot = f"{base_plot}. {dialogue_prompt}. Style: {style_prompt}"
                    else:
                        plot = f"{base_plot}. Style: {style_prompt}"

                    character_phot_list = [
                        os.path.join(self.character_photo_path, i.replace(" ", "_"), "best.png")
                        for i in character_list
                    ]

                    save_path = os.path.join(
                        self.video_save_path,
                        sub_script_name + "|" + scene_name + "|" + shot_name + ".jpg",
                    )
                    save_path = save_path.replace(" ", "_")
                    video_path = save_path.replace(".jpg", ".mp4")

                    all_shots.append({
                        "sub_script_name": sub_script_name,
                        "scene_name": scene_name,
                        "shot_name": shot_name,
                        "plot": plot,
                        "character_phot_list": character_phot_list,
                        "character_box": character_list,
                        "subtitle": subtitle,
                        "save_path": save_path,
                        "video_path": video_path,
                        "size": (1024, 512),
                    })

        print(f"\n[Stage 0] Total collected shots: {len(all_shots)}")

        # ------------------------------------------------------------
        # Pass 1: 先生成所有图片（只生成 jpg，不生成 mp4）
        # ------------------------------------------------------------
        print("\n[Stage 1] Generating all images first...\n")

        for idx, shot in enumerate(all_shots, start=1):
            save_path = shot["save_path"]

            if os.path.exists(save_path) and os.path.getsize(save_path) > 1024:
                print(f"[{idx}/{len(all_shots)}] Reuse existing image: {save_path}")
                continue

            print(f"[{idx}/{len(all_shots)}] Generate image: {save_path}")
            self.tools.gen.predict(
                shot["plot"],
                shot["character_phot_list"],
                shot["character_box"],
                save_path,
                shot["size"],
            )

        # ------------------------------------------------------------
        # Pass 2: 批量生成视频
        # ------------------------------------------------------------
        print("\n[Stage 2] Batch generating videos...\n")

        video_jobs = []
        for shot in all_shots:
            if os.path.exists(shot["video_path"]) and os.path.getsize(shot["video_path"]) > 1024:
                print(f"Skip existing video: {shot['video_path']}")
                continue

            video_jobs.append({
                "prompt": shot["plot"],
                "image_path": shot["save_path"],
                "video_save_path": shot["video_path"],
                "size": shot["size"],
            })

        print(f"\n[Stage 2] Pending video jobs: {len(video_jobs)}")

        if not video_jobs:
            print("[Stage 2] No new videos need to be generated.")
            return

        # 如果当前 Image2Video 支持批量，就批量；
        # 不支持则自动回退到顺序生成
        self.tools.image2video.predict_batch(video_jobs)

        print("\n[Stage 2] Video generation done.\n")

    # def VideoAudioGen(self):
    #     data = self.read_json(self.shot_path)
    #     sub_script_list = data["Sub-Script"]

    #     for _, sub_script_name in enumerate(sub_script_list):
    #         scene_list = sub_script_list[sub_script_name]["Scene Annotation"]["Scene"]
    #         for scene_name in scene_list:
    #             shot_lists = scene_list[scene_name]["Shot Annotation"]["Shot"]
    #             for shot_name in shot_lists:
    #                 shot_info = shot_lists[shot_name]
    #                 # 修改生成影片的风格
    #                 style_prompt = (
    #                     "animated feature film, high-quality animation movie, "
    #                     "consistent character design, cinematic composition, "
    #                     "expressive acting, clean line art, soft shading, "
    #                     "detailed background painting, smooth motion, "
    #                     "visually coherent across shots"
    #                     "Do not add any text overlays or subtitles in the video. "
    #                 )
    #                 if self.sample_model == "ROICtrl":
    #                     base_plot = shot_info["Coarse Plot"]
    #                 else:
    #                     base_plot = shot_info["Plot/Visual Description"]

    #                 character_list = shot_info["Involving Characters"]
    #                 subtitle = shot_info["Subtitles"]

    #                 dialogue_prompt = self.build_dialogue_prompt(subtitle)

    #                 if dialogue_prompt:
    #                     plot = f"{base_plot}. {dialogue_prompt}. Style: {style_prompt}"
    #                 else:
    #                     plot = f"{base_plot}. Style: {style_prompt}"    

    #                 character_phot_list = [
    #                     os.path.join(self.character_photo_path, i.replace(" ", "_"), "best.png")
    #                     for i in character_list
    #                 ]
    #                 save_path = os.path.join(
    #                     self.video_save_path,
    #                     sub_script_name + "|" + scene_name + "|" + shot_name + ".jpg",
    #                 )
    #                 save_path = save_path.replace(" ", "_")
    #                 video_path = save_path.replace(".jpg", ".mp4")

    #                 if os.path.exists(video_path):
    #                     print("Skip existing video:", video_path)
    #                     continue

    #                 print("Save the video to path:", save_path)
    #                 character_box = character_list

    #                 self.tools.sample(
    #                     plot,
    #                     character_phot_list,
    #                     character_box,
    #                     subtitle,
    #                     save_path,
    #                     (1024, 512)
    #                 )
    
    def Final(self, allow_incomplete=True):
        """
        根据 Step_3_shot_results.json 中的 shot 顺序来拼接最终视频。

        参数:
            allow_incomplete:
                - False: 只要有任何预期片段缺失，就直接报错，不生成 final_video
                - True : 缺失片段时跳过，只拼接已有片段
        """
        data = self.read_json(self.shot_path)
        sub_script_list = data["Sub-Script"]

        # ------------------------------------------------------------
        # 1. 先按剧情顺序收集“应该存在”的视频片段路径
        # ------------------------------------------------------------
        expected_video_paths = []

        for _, sub_script_name in enumerate(sub_script_list):
            scene_list = sub_script_list[sub_script_name]["Scene Annotation"]["Scene"]

            for scene_name in scene_list:
                scene_data = scene_list[scene_name]

                if "Shot Annotation" not in scene_data:
                    print(f"[Final] Skip scene without Shot Annotation: {sub_script_name} | {scene_name}")
                    continue

                if "Shot" not in scene_data["Shot Annotation"]:
                    print(f"[Final] Skip scene without Shot list: {sub_script_name} | {scene_name}")
                    continue

                shot_lists = scene_data["Shot Annotation"]["Shot"]

                for shot_name in shot_lists:
                    video_path = os.path.join(
                        self.video_save_path,
                        sub_script_name + "|" + scene_name + "|" + shot_name + ".mp4",
                    )
                    video_path = video_path.replace(" ", "_")
                    expected_video_paths.append(video_path)

        print(f"[Final] Expected video clips: {len(expected_video_paths)}")

        # ------------------------------------------------------------
        # 2. 检查哪些视频存在，哪些缺失
        # ------------------------------------------------------------
        existing_video_paths = []
        missing_video_paths = []

        for video_path in expected_video_paths:
            if os.path.exists(video_path) and os.path.getsize(video_path) > 1024:
                existing_video_paths.append(video_path)
            else:
                missing_video_paths.append(video_path)

        if missing_video_paths:
            print("\n[Final] Missing video clips:")
            for p in missing_video_paths:
                print("  ", p)

            if not allow_incomplete:
                raise RuntimeError(
                    f"[Final] There are {len(missing_video_paths)} missing video clips. "
                    f"Set allow_incomplete=True if you want to concatenate only existing clips."
                )
            else:
                print(f"[Final] allow_incomplete=True, will concatenate only existing clips.")

        if not existing_video_paths:
            raise RuntimeError("[Final] No valid video clips found for concatenation.")

        # ------------------------------------------------------------
        # 3. 按顺序拼接已有视频
        # ------------------------------------------------------------
        clips = []
        final_video = None

        try:
            for video_path in existing_video_paths:
                clip = VideoFileClip(video_path)
                clips.append(clip)

            final_video = concatenate_videoclips(clips, method="compose")

            final_video_path = os.path.join(self.video_save_path, "final_video.mp4")

            # 如果之前已有旧的 final_video.mp4，先删掉，避免覆盖异常
            if os.path.exists(final_video_path):
                os.remove(final_video_path)

            print(f"\n[Final] Writing final video to: {final_video_path}")
            final_video.write_videofile(
                final_video_path,
                codec="libx264",
                audio_codec="aac",
            )

            print(f"[Final] Done: {final_video_path}")

        finally:
            # 释放资源，避免文件句柄占用
            if final_video is not None:
                try:
                    final_video.close()
                except Exception:
                    pass

            for clip in clips:
                try:
                    clip.close()
                except Exception:
                    pass

    # def Final(self):
    #     directory = self.video_save_path
    #     mp4_files = [f for f in os.listdir(directory) if f.endswith(".mp4")]
    #     mp4_files.sort()

    #     clips = []
    #     for file in mp4_files:
    #         file_path = os.path.join(directory, file)
    #         clip = VideoFileClip(file_path)
    #         clips.append(clip)

    #     final_video = concatenate_videoclips(clips)
    #     final_video_path = os.path.join(directory, "final_video.mp4")
    #     final_video.write_videofile(final_video_path, codec="libx264")


# def main():
#     args = parse_args()
#     script_path = args.script_path
#     character_photo_path = args.character_photo_path
#     movie_director = ScriptBreakAgent(
#         args,
#         sample_model=args.gen_model,
#         audio_model=args.audio_model,
#         talk_model=args.talk_model,
#         Image2Video=args.Image2Video,
#         script_path=script_path,
#         character_photo_path=character_photo_path,
#         save_mode="video",
#     )

#     # movie_director.ScriptBreak()
#     # movie_director.ScenePlanning()
#     # movie_director.ShotPlotCreate()
#     movie_director.VideoAudioGen()
#     movie_director.Final()


# if __name__ == "__main__":
#     main()

def main():
    args = parse_args()
    script_path = args.script_path
    character_photo_path = args.character_photo_path

    movie_director = ScriptBreakAgent(
        args,
        sample_model=args.gen_model,
        audio_model=args.audio_model,
        talk_model=args.talk_model,
        Image2Video=args.Image2Video,
        script_path=script_path,
        character_photo_path=character_photo_path,
        save_mode="video",
    )

    # movie_director.ScriptBreak()
    # movie_director.ScenePlanning()
    # movie_director.ShotPlotCreate()

    try:
        movie_director.VideoAudioGen()
    except Exception as e:
        print(f"[main] VideoAudioGen failed, but continue to Final: {e}")

    try:
        movie_director.Final(allow_incomplete=True)
    except Exception as e:
        print(f"[main] Final failed: {e}")


if __name__ == "__main__":
    main()
