import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# 添加上一级路径
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from utils.gemini_client import GeminiClient
from utils.gemini_image_client import GeminiImageClient
from pipelines.wan27_r2v_pipe import Wan27R2VPipe


def load_story_input(args) -> Tuple[str, str]:
    if getattr(args, "novel_txt", None):
        if not os.path.exists(args.novel_txt):
            raise FileNotFoundError(f"Novel txt not found: {args.novel_txt}")
        with open(args.novel_txt, "r", encoding="utf-8") as f:
            return str(f.read().strip()), "novel_txt"

    if args.user_input is not None and str(args.user_input).strip():
        return str(args.user_input).strip(), "user_input"

    if os.path.exists("user_input.txt"):
        with open("user_input.txt", "r", encoding="utf-8") as f:
            return str(f.read().strip()), "user_input_txt"

    raise ValueError(
        "No user prompt provided. Please provide --user_input, --novel_txt, or user_input.txt."
    )


def read_api_key(config_path: str = "configs/config.txt") -> str:
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(
            f"Missing API key file: {config_path}\n"
            "Create configs/config.txt and put your Gemini API key inside."
        )
    return config_file.read_text(encoding="utf-8").strip()


def slugify(text: str) -> str:
    text = re.sub(r"[^\w]+", "_", text.strip())
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "story"


def ensure_dir(path: str) -> str:
    Path(path).mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj: Any, path: str):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class VGoTGeminiWan27:
    def __init__(self, args):
        self.args = args
        api_key = read_api_key(args.config_path)
        self.llm = GeminiClient(
            api_key=api_key,
            model=args.gemini_llm_model,
            base_url=args.gemini_base_url,
        )
        self.vlm = GeminiClient(
            api_key=api_key,
            model=args.gemini_vlm_model,
            base_url=args.gemini_base_url,
        )
        self.image_gen = GeminiImageClient(
            api_key=api_key,
            model=args.gemini_image_model,
            base_url=args.gemini_base_url,
        )
        self.video_gen = Wan27R2VPipe(args)

    @staticmethod
    def _extract_json_text(text: str) -> str:
        text = text.strip()
        if text.startswith("```"):
            m = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
            if m:
                return m.group(1).strip()

        for left, right in [("[", "]"), ("{", "}")]:
            s = text.find(left)
            e = text.rfind(right)
            if s != -1 and e != -1 and e > s:
                candidate = text[s:e + 1]
                try:
                    json.loads(candidate)
                    return candidate
                except Exception:
                    pass
        return text

    def _generate_json(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.4,
        top_p: float = 0.95,
        max_retry: int = 4,
        sleep_base: float = 3.0,
    ) -> Any:
        last_error = None
        for attempt in range(max_retry):
            try:
                text = self.llm.generate(
                    prompt=prompt,
                    system_instruction=system_instruction,
                    temperature=temperature,
                    top_p=top_p,
                )
                return json.loads(self._extract_json_text(text))
            except Exception as e:
                last_error = e
                if attempt < max_retry - 1:
                    time.sleep(sleep_base * (attempt + 1))
        raise last_error

    def _generate_text(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.4,
        top_p: float = 0.95,
        max_retry: int = 4,
        sleep_base: float = 3.0,
    ) -> str:
        last_error = None
        for attempt in range(max_retry):
            try:
                return self.llm.generate(
                    prompt=prompt,
                    system_instruction=system_instruction,
                    temperature=temperature,
                    top_p=top_p,
                )
            except Exception as e:
                last_error = e
                if attempt < max_retry - 1:
                    time.sleep(sleep_base * (attempt + 1))
        raise last_error

    def split_dialogue_from_prompt(self, scene_prompt: str):
        """
        从 shot prompt 里拆出 Dialogue 行。
        返回:
            visual_prompt: 去掉 Dialogue 行后的 prompt
            dialogue: Dialogue 的内容，如果没有则返回 None
        """
        dialogue = None
        visual_lines = []

        for line in scene_prompt.splitlines():
            stripped = line.strip()
            if stripped.startswith("Dialogue:"):
                dialogue = stripped.split("Dialogue:", 1)[1].strip()
            else:
                visual_lines.append(line)

        visual_prompt = "\n".join(visual_lines).strip()
        return visual_prompt, dialogue

    def _script_files_exist(self, base_path: Path) -> bool:
        required = [
            base_path / "short_shot_description.txt",
            base_path / "adapted_story_source.txt",
            base_path / "avatar_prompt.json",
            base_path / "image_prompt_pairs.json",
        ]
        return all(p.exists() for p in required)

    def _normalize_paths_for_current_story(self):
        base_path = Path(self.args.base_path)
        self.args.prompt_path = str(base_path)
        self.args.avatar_json_path = str(base_path / "avatar_prompt.json")
        self.args.keyframe_json_path = str(base_path / "image_prompt_pairs.json")
        self.args.keyframe_path = str(base_path / "KeyFrames")
        self.args.shot_save_path = str(base_path / "Shot_Videos")

    def prepare_story_source(self, raw_story_text: str, input_mode: str) -> str:
        if input_mode != "novel_txt" and len(raw_story_text) <= 12000:
            return raw_story_text

        if len(raw_story_text) <= 12000:
            return raw_story_text

        prompt = f"""
You are adapting a long novel into a multi-shot cinematic video.
Compress the story into a compact planning source for downstream generation.

Requirements:
- Keep the main plot, main characters, and chronology.
- Keep visual details that are useful for storyboard generation.
- Write in English.
- Do NOT output JSON.
- Use these sections:
Story Summary:
Main Characters:
Key Events:
Visual Notes:

Novel:
{raw_story_text}
"""
        return self._generate_text(
            prompt=prompt,
            temperature=0.3,
            top_p=0.9,
        ).strip()

    def infer_story_name(self, user_input: str) -> str:
        prompt = (
            "Create a short concise story title using only English letters, digits and underscores. "
            "Output only the title.\n\n"
            f"Story description: {user_input}"
        )
        name = self._generate_text(prompt=prompt, temperature=0.4)
        return slugify(name)

    def get_system_prompts(self, user_input: str, story_name: str, num_shot: int, prompt_path: str) -> Dict[str, str]:
        num_stages = min(6, max(3, num_shot // 5))
        return {
            "short_shots": f"""
You are a professional screenwriter.
Turn the user's request into exactly {num_shot} one-sentence shot descriptions.
Each description should be just one sentence, but should vividly describe a scene, including details of scene settings, objects, and emotional tone.
Rules:
- Each line must be one shot.
- Keep the narrative coherent across shots.
- Stable main characters, logical scene changes, cinematic wording.
- No numbering explanations outside the shot lines.
- The language you write must be consistent with the story's context.
Story request: The story should be animated film with a Ghibli-like style, faithfully depicting the story, characters, and emotions conveyed in the provided script. Each scene should be carefully crafted to capture the essence of the narrative, with attention to detail in character expressions, backgrounds, and overall atmosphere. The entire film must remain in a consistent 2D anime movie style, using anime-style faces, anime-style eyes, clean cel-shading, stylized line art, and consistent animated-film character design across all shots.
""".strip(),
            "avatars": f"""
You are a professional character concept artist.
Based on the story's short shot descriptions, create exactly {num_stages} avatar objects as a JSON array.
And the language you write must be consistent with the shot short descriptions.
Each object must contain:
- "ip_image_path": "{prompt_path}/Avatars/avatar_{story_name}_STAGE_NAME.png"
- "prompt": a detailed image-generation prompt with these five labeled sections:
  Character:
  Background:
  Relation:
  Camera Pose:
  HDR Description:
Rules:
- Reflect different stages / identities / looks needed by the story.
- JSON only.
""".strip(),
            "shot_pairs": f"""
You are a film director and storyboard artist.
You will receive:
1) short shot descriptions
2) avatar JSON objects

Create a JSON array with exactly {num_shot} objects.
Each object must contain:
- "ip_image_path": one chosen avatar image path from the avatar JSON
- "prompt": a detailed scene prompt with these six labeled sections:
  Character:
  Background:
  Relation:
  Camera Pose:
  Dialogue:
  HDR Description:

Rules:
- One object per shot, in story order.
- Pick avatar paths logically.
- Keep identities and scene evolution coherent.
- If a character is speaking, explicitly write the spoken line in the Dialogue section.
- Dialogue should be short, natural, and visually performable in one shot.
- Example dialogue format:
  Zhou Yuan: "Is it really you?"
  Lin Xia: "I thought you'd never come back."
- The dialogue language must be consistent with the story context. If the story is in Chinese, the dialogue must be in Chinese. If the story is in English, the dialogue must be in English.
- If there is no speaking in this shot, write:
  Dialogue: None
- JSON only.
""".strip(),
        }

    def generate_story_package(self, user_input: str, story_name: str, prompt_path: str) -> Dict[str, Any]:
        prompts = self.get_system_prompts(user_input, story_name, self.args.num_shot, prompt_path)
        num_stages = min(6, max(3, self.args.num_shot // 5))

        system_instruction = f"""
You need to complete four tasks and return one JSON object only.

Task 1:
Classify the story into one of:
1 = character life story
2 = multi-character adventure
3 = flexible narrative / event-based story

Task 2:
Follow this instruction exactly to generate short shot descriptions:
{prompts["short_shots"]}

Task 3:
Follow this instruction exactly to generate avatar objects:
{prompts["avatars"]}

Task 4:
Follow this instruction exactly to generate shot-level image prompt pairs:
{prompts["shot_pairs"]}

Return a JSON object with exactly these keys:
- "story_type": "1" or "2" or "3"
- "short_shot_descriptions": array of exactly {self.args.num_shot} strings
- "avatars": array of exactly {num_stages} objects
- "image_prompt_pairs": array of exactly {self.args.num_shot} objects

Rules:
- JSON only
- No markdown fences
- Keep all generated paths coherent
- Keep all arrays complete
""".strip()

        package = self._generate_json(
            prompt=user_input,
            system_instruction=system_instruction,
            temperature=0.4,
            top_p=0.9,
        )

        if not isinstance(package, dict):
            raise ValueError("Story package generation failed: expected JSON object.")

        story_type = str(package.get("story_type", "3")).strip()
        if story_type not in {"1", "2", "3"}:
            story_type = "3"

        short_shots = package.get("short_shot_descriptions", [])
        if not isinstance(short_shots, list):
            short_shots = []
        short_shots = [str(x).strip() for x in short_shots if str(x).strip()][: self.args.num_shot]

        if len(short_shots) < self.args.num_shot:
            strict_prompt = (
                f"Return exactly {self.args.num_shot} shot descriptions as a JSON array of strings.\n"
                f"Story: {user_input}"
            )
            fallback_shots = self._generate_json(prompt=strict_prompt, temperature=0.4)
            if isinstance(fallback_shots, list):
                short_shots = [str(x).strip() for x in fallback_shots if str(x).strip()][: self.args.num_shot]

        avatars = package.get("avatars", [])
        if not isinstance(avatars, list):
            avatars = []

        cleaned_avatars = []
        for idx, item in enumerate(avatars):
            if not isinstance(item, dict):
                continue
            ip_path = str(item.get("ip_image_path", f"{prompt_path}/Avatars/avatar_{story_name}_{idx}.png"))
            prompt = str(item.get("prompt", "")).strip()
            if not prompt:
                continue
            cleaned_avatars.append({
                "ip_image_path": ip_path,
                "prompt": prompt,
            })

        if not cleaned_avatars:
            cleaned_avatars = self._generate_json(
                prompt="\n".join(short_shots),
                system_instruction=prompts["avatars"],
                temperature=0.4,
                top_p=0.9,
            )

        image_pairs = package.get("image_prompt_pairs", [])
        if not isinstance(image_pairs, list):
            image_pairs = []

        cleaned_pairs = []
        for item in image_pairs:
            if not isinstance(item, dict):
                continue
            ip_path = str(item.get("ip_image_path", ""))
            prompt = str(item.get("prompt", "")).strip()
            if not prompt:
                continue
            cleaned_pairs.append({
                "ip_image_path": ip_path,
                "prompt": prompt,
            })

        if len(cleaned_pairs) < self.args.num_shot:
            payload = {
                "short_shot_descriptions": short_shots,
                "avatars": cleaned_avatars,
            }
            cleaned_pairs = self._generate_json(
                prompt=json.dumps(payload, ensure_ascii=False, indent=2),
                system_instruction=prompts["shot_pairs"],
                temperature=0.5,
                top_p=0.95,
            )

        if not isinstance(cleaned_pairs, list):
            raise ValueError("image_prompt_pairs generation failed: expected JSON array.")

        cleaned_pairs = [
            {
                "ip_image_path": str(item.get("ip_image_path", "")),
                "prompt": str(item.get("prompt", "")).strip(),
            }
            for item in cleaned_pairs
            if isinstance(item, dict) and str(item.get("prompt", "")).strip()
        ][: self.args.num_shot]

        if len(short_shots) != self.args.num_shot:
            raise ValueError(f"Expected {self.args.num_shot} short shots, got {len(short_shots)}.")
        if len(cleaned_pairs) != self.args.num_shot:
            raise ValueError(f"Expected {self.args.num_shot} image prompt pairs, got {len(cleaned_pairs)}.")

        return {
            "story_type": story_type,
            "short_shot_descriptions": short_shots,
            "avatars": cleaned_avatars,
            "image_prompt_pairs": cleaned_pairs,
        }

    def depart_script_generation(self) -> Dict[str, Any]:
        raw_story_text, input_mode = load_story_input(args=self.args)
        story_source = self.prepare_story_source(raw_story_text, input_mode)
        self.args.user_input = story_source

        if not self.args.story_name:
            self.args.story_name = self.infer_story_name(story_source)

        base_path = (
            Path(self.args.base_path)
            / f"seed{self.args.seed}"
            / self.args.story_name
        )

        self.args.base_path = str(base_path)
        self._normalize_paths_for_current_story()
        short_desc_path = str(Path(self.args.base_path) / "short_shot_description.txt")
        adaptation_path = str(Path(self.args.base_path) / "adapted_story_source.txt")

        ensure_dir(self.args.base_path)
        ensure_dir(self.args.keyframe_path)
        ensure_dir(self.args.shot_save_path)
        ensure_dir(str(Path(self.args.base_path) / "Avatars"))

        if self.args.skip_existing and self._script_files_exist(Path(self.args.base_path)):
            print("[Skip] Existing script/json files found, reuse them.")
            return {
                "input_mode": input_mode,
                "raw_story_text": raw_story_text,
                "adapted_story_source": Path(adaptation_path).read_text(encoding="utf-8"),
                "adaptation_path": adaptation_path,
                "short_shot_descriptions": Path(short_desc_path).read_text(encoding="utf-8").splitlines(),
                "avatars": load_json(self.args.avatar_json_path),
                "image_prompt_pairs": load_json(self.args.keyframe_json_path),
                "short_desc_path": short_desc_path,
            }

        with open(adaptation_path, "w", encoding="utf-8") as f:
            f.write(story_source)

        package = self.generate_story_package(
            user_input=story_source,
            story_name=self.args.story_name,
            prompt_path=self.args.prompt_path,
        )

        self.args.story_type = package["story_type"]
        short_shots = package["short_shot_descriptions"]
        avatars = package["avatars"]
        pairs = package["image_prompt_pairs"]

        Path(short_desc_path).write_text("\n".join(short_shots), encoding="utf-8")
        save_json(avatars, self.args.avatar_json_path)
        save_json(pairs, self.args.keyframe_json_path)

        return {
            "input_mode": input_mode,
            "raw_story_text": raw_story_text,
            "adapted_story_source": story_source,
            "adaptation_path": adaptation_path,
            "short_shot_descriptions": short_shots,
            "avatars": avatars,
            "image_prompt_pairs": pairs,
            "short_desc_path": short_desc_path,
        }

    def _fix_avatar_path(self, ip_path: str) -> str:
        p = Path(ip_path)
        if p.is_absolute():
            return str(p)
        return str((Path(self.args.base_path) / "Avatars" / p.name).resolve())

    def avatar_generation(self):
        avatars = load_json(self.args.avatar_json_path)
        for item in avatars:
            item["ip_image_path"] = self._fix_avatar_path(item["ip_image_path"])

        save_json(avatars, self.args.avatar_json_path)
        for idx, item in enumerate(avatars):
            out_path = item["ip_image_path"]
            prompt = item["prompt"]

            if self.args.skip_existing and Path(out_path).exists():
                print(f"[Skip Avatar] {idx}: {out_path}")
                continue

            print(f"[Avatar] {idx}: {out_path}")
            self.image_gen.generate_image(
                prompt=prompt,
                output_path=out_path,
                reference_image=None,
            )

    def keyframe_generation(self):
        pairs = load_json(self.args.keyframe_json_path)
        ensure_dir(self.args.keyframe_path)
        for idx, item in enumerate(pairs):
            ref_path = self._fix_avatar_path(item["ip_image_path"])
            visual_prompt, dialogue = self.split_dialogue_from_prompt(item["prompt"])
            out_path = str(Path(self.args.keyframe_path) / f"sample_ip_{idx}.jpg")

            if self.args.skip_existing and Path(out_path).exists():
                print(f"[Skip Keyframe] {idx}: {out_path}")
                continue

            print(f"[Keyframe] {idx}: {out_path} | ref={ref_path}")
            self.image_gen.generate_image(
                prompt=visual_prompt,
                output_path=out_path,
                reference_image=ref_path if Path(ref_path).exists() else None,
                reference_mime_type="image/png" if ref_path.lower().endswith(".png") else "image/jpeg",
            )

    # def keyframe_generation(self):
    #     pairs = load_json(self.args.keyframe_json_path)
    #     ensure_dir(self.args.keyframe_path)
    #     for idx, item in enumerate(pairs):
    #         ref_path = self._fix_avatar_path(item["ip_image_path"])
    #         prompt = item["prompt"]
    #         out_path = str(Path(self.args.keyframe_path) / f"sample_ip_{idx}.jpg")

    #         if self.args.skip_existing and Path(out_path).exists():
    #             print(f"[Skip Keyframe] {idx}: {out_path}")
    #             continue

    #         print(f"[Keyframe] {idx}: {out_path} | ref={ref_path}")
    #         self.image_gen.generate_image(
    #             prompt=prompt,
    #             output_path=out_path,
    #             reference_image=ref_path if Path(ref_path).exists() else None,
    #             reference_mime_type="image/png" if ref_path.lower().endswith(".png") else "image/jpeg",
    #         )
    def make_video_prompt(self, scene_prompt: str) -> str:
        visual_prompt, dialogue = self.split_dialogue_from_prompt(scene_prompt)

        if dialogue is None or dialogue.lower() == "none":
            return (
                "Generate a cinematic video shot. "
                "No one is speaking in this shot. "
                "Do not generate speech, lip movement, background music, or sound effects. "
                f"Scene description: {visual_prompt}"
            )

        return (
            "Generate a cinematic video shot with spoken dialogue. "
            f'The character clearly says this line aloud: "{dialogue}". '
            "Generate audible speech for this line, with natural lip movement and facial expression. "
            "Do not add background music or other sound effects. "
            f"Scene description: {visual_prompt}"
        )
    
    # def make_video_prompt(self, scene_prompt: str) -> str:
    #     visual_prompt, dialogue = self.split_dialogue_from_prompt(scene_prompt)

    #     if dialogue is None or dialogue.lower() == "none":
    #         return (
    #             "Generate a cinematic video shot. "
    #             "The video must begin from the provided first frame and preserve identity, clothes, style and environment consistency. "
    #             "This shot contains no dialogue. "
    #             "Do not make the character appear to be speaking. "
    #             "Keep the mouth neutral or naturally closed. "
    #             "No lip movement, no vocal performance, no dialogue audio, no extra sound effects, no background music. "
    #             "Allow natural silent motion, subtle camera movement, and smooth action progression. "
    #             "IMPORTANT: Do not add any text overlays or subtitles in the video. "
    #             f"Scene description: {visual_prompt}"
    #         )

    #     return (
    #         "Generate a cinematic video shot. "
    #         "The video must begin from the provided first frame and preserve identity, clothes, style and environment consistency. "
    #         "This shot contains dialogue. "
    #         "Make the speaking action visually clear: visible mouth movement, natural facial expression, and conversational body language. "
    #         "The character should appear to be saying the exact line written here: "
    #         f"{dialogue}. "
    #         "Keep the speaking performance stable, emotionally appropriate, and synchronized with the scene mood. "
    #         "Do not add any text overlays or subtitles in the video. "
    #         "Do not generate any sound effects or background music except the dialogue audio. "
    #         f"Scene description: {visual_prompt}"
    #     )

    # @staticmethod
    # def make_video_prompt(scene_prompt: str) -> str:
    #     return (
    #         "Generate a cinematic video shot. "
    #         "The video must begin from the provided first frame and preserve identity, clothes, style and environment consistency. "
    #         "If the scene includes dialogue, make the speaking action visually clear: visible mouth movement, natural facial expression, and conversational body language. "
    #         "The character should appear to be saying the exact line written in the Dialogue section. "
    #         "Keep the speaking performance stable, emotionally appropriate, and synchronized with the scene mood. "
    #         "Allow natural motion, subtle camera movement, clear talking gestures, and smooth action progression. "
    #         "IMPORTANT: Do not add any text overlays or subtitles in the video. "
    #         "IMPORTANT: Do not generate any other sound effects or background music except for the dialogue audio."
    #         f"Scene description: {scene_prompt}"
    #     )

    # @staticmethod
    # def make_video_prompt(scene_prompt: str) -> str:
    #     return (
    #         "Generate a cinematic realistic video shot. "
    #         "The video must begin from the provided first frame and preserve identity, clothes, style and environment consistency. "
    #         "Allow natural motion, subtle camera movement, realistic detail and smooth action progression. "
    #         f"Scene description: {scene_prompt}"
    #     )

    def shot_generation(self):
        pairs = load_json(self.args.keyframe_json_path)
        ensure_dir(self.args.shot_save_path)
        sample_dir = Path(self.args.shot_save_path) / "samples_separate"
        ensure_dir(str(sample_dir))
        failed_shots: List[Dict[str, Any]] = []

        for idx, item in enumerate(pairs):
            keyframe_path = Path(self.args.keyframe_path) / f"sample_ip_{idx}.jpg"
            video_out = sample_dir / f"shot_{idx:03d}.mp4"

            if self.args.skip_existing and video_out.exists():
                print(f"[Skip Shot] {idx}: {video_out}")
                continue

            try:
                if not keyframe_path.exists():
                    raise FileNotFoundError(f"Missing keyframe image: {keyframe_path}")

                prompt = self.make_video_prompt(item["prompt"])
                print(f"[Shot] {idx}: {video_out}")
                self.video_gen.predict(
                    prompt=prompt,
                    image_path=str(keyframe_path),
                    video_save_path=str(video_out),
                    size=(self.args.width, self.args.height),
                )
            except Exception as e:
                failed_shots.append({
                    "shot_index": idx,
                    "keyframe_path": str(keyframe_path),
                    "video_path": str(video_out),
                    "error": repr(e),
                })
                print(f"[Shot:FAILED] {idx}: {e}")
                if self.args.strict_shot_generation:
                    raise

        if failed_shots:
            failed_path = Path(self.args.shot_save_path) / "failed_shots.json"
            save_json(failed_shots, str(failed_path))
            print(f"[Shot] {len(failed_shots)} shots failed and were skipped. Details: {failed_path}")

    def concat_videos(self):
        sample_dir = Path(self.args.shot_save_path) / "samples_separate"
        videos = sorted(
            video for video in sample_dir.glob("shot_*.mp4")
            if video.is_file() and video.stat().st_size > 0
        )
        if not videos:
            print("[Concat] No shot videos found, skipping final concat.")
            return
        list_path = sample_dir / "concat_list.txt"
        list_path.write_text(
            "\n".join([f"file '{v.resolve()}'" for v in videos]),
            encoding="utf-8"
        )
        final_path = Path(self.args.shot_save_path) / "final_video.mp4"
        cmd = [
            "ffmpeg", "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(list_path),
            "-c", "copy",
            str(final_path),
        ]
        print("[Concat] " + " ".join(cmd))
        try:
            subprocess.run(cmd, check=True)
        except Exception:
            cmd = [
                "ffmpeg", "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", str(list_path),
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                str(final_path),
            ]
            print("[Concat:FALLBACK] " + " ".join(cmd))
            subprocess.run(cmd, check=True)

    def run(self):
        if self.args.use_exist_prompt:
            base_path = Path(self.args.use_exist_prompt)
            self.args.base_path = str(base_path)
            self._normalize_paths_for_current_story()
        else:
            self.depart_script_generation()

        if self.args.run_avatar_generation:
            self.avatar_generation()
        if self.args.run_keyframe_generation:
            self.keyframe_generation()
        if self.args.run_shot_generation:
            self.shot_generation()
        if self.args.concat_final_video:
            self.concat_videos()


def parse_args():
    parser = argparse.ArgumentParser(description="VGoT -> Gemini 2.5 Pro + Gemini 3.1 Flash Image + Wan2.7-R2V")
    parser.add_argument("--config_path", type=str, default="configs/config.txt")
    parser.add_argument("--user_input", type=str, default=None, help="User input prompt.")
    parser.add_argument("--novel_txt", type=str, default=None, help="Optional novel text file to provide more context.")
    parser.add_argument("--story_name", type=str, default="", help="Optional story name.")
    parser.add_argument("--num_shot", type=int, default=20, help="Number of shots.")
    parser.add_argument("--story_type", type=str, default=None, help="1/2/3. Auto inferred if empty.")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--use_exist_prompt", type=str, default=None, help="Existing story folder. If provided, skip script generation.")
    parser.add_argument("--base_path", type=str, default="asset", help="Base output path.")
    parser.add_argument("--skip_existing", action="store_true", default=False, help="Skip existing scripts/images/videos.")

    parser.add_argument("--avatar_json_path", type=str, default=None)
    parser.add_argument("--keyframe_json_path", type=str, default=None)
    parser.add_argument("--keyframe_path", type=str, default=None)
    parser.add_argument("--prompt_path", type=str, default=None)
    parser.add_argument("--shot_save_path", type=str, default=None)

    parser.add_argument("--height", type=int, default=576)
    parser.add_argument("--width", type=int, default=1024)

    parser.add_argument("--gemini_base_url", type=str, default="https://api.qingyuntop.top")
    parser.add_argument("--gemini_llm_model", type=str, default="gemini-3.1-pro-preview")
    parser.add_argument("--gemini_vlm_model", type=str, default="gemini-3.1-pro-preview")
    parser.add_argument("--gemini_image_model", type=str, default="gemini-3.1-flash-image-preview")

    # Wan2.7 settings
    parser.add_argument("--wan_api_key", type=str, default=None, help="DashScope API key. If omitted, use DASHSCOPE_API_KEY.")
    parser.add_argument("--wan_base_url", type=str, default="https://dashscope.aliyuncs.com")
    parser.add_argument("--wan_model", type=str, default="wan2.7-r2v")
    parser.add_argument("--wan_resolution", type=str, default="1080P")
    parser.add_argument("--wan_duration", type=int, default=5)
    parser.add_argument("--wan_seed", type=int, default=12345)
    parser.add_argument("--wan_poll_interval", type=int, default=10)
    parser.add_argument("--wan_poll_timeout", type=int, default=1800)
    parser.add_argument("--wan_watermark", action="store_true", default=False)
    parser.add_argument("--wan_prompt_extend", action="store_true", default=False)
    parser.add_argument(
        "--wan_negative_prompt",
        type=str,
        default="low quality, blurry, flickering, distorted body, bad anatomy, unstable camera, watermark, text artifacts, extra limbs, broken face, chaotic background",
    )

    parser.add_argument("--run_avatar_generation", action="store_true", default=True)
    parser.add_argument("--run_keyframe_generation", action="store_true", default=True)
    parser.add_argument("--run_shot_generation", action="store_true", default=True)
    parser.add_argument("--concat_final_video", action="store_true", default=True)
    parser.add_argument(
        "--strict_shot_generation",
        action="store_true",
        default=False,
        help="Fail the whole story if any individual shot video fails.",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    if not args.use_exist_prompt and not args.user_input and not args.novel_txt:
        raise ValueError("Please provide --user_input, --novel_txt, or use --use_exist_prompt to reuse an existing story folder.")
    pipeline = VGoTGeminiWan27(args)
    pipeline.run()


if __name__ == "__main__":
    main()
