import os
import sys
sys.path.append("..")
sys.path.append(".")
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from utils.gemini_client import GeminiClient
from utils.gemini_image_client import GeminiImageClient
from pipelines.ltx23_pipe import LTX23_pipe


def read_api_key(config_path: str) -> str:
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(
            f"Missing API key file: {config_path}\n"
            "Create configs/config.txt and put your Gemini API key inside."
        )
    key = config_file.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError(f"API key file is empty: {config_path}")
    return key


def ensure_dir(path: str) -> str:
    Path(path).mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj: Any, path: str):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def slugify(text: str) -> str:
    text = re.sub(r"[^\w]+", "_", text.strip())
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "story"


def load_story_input(args) -> Tuple[str, str]:
    if getattr(args, "novel_txt", None):
        if not os.path.exists(args.novel_txt):
            raise FileNotFoundError(f"Novel txt not found: {args.novel_txt}")
        with open(args.novel_txt, "r", encoding="utf-8") as f:
            return f.read().strip(), "novel_txt"

    if getattr(args, "user_input", None) is not None and str(args.user_input).strip():
        return str(args.user_input).strip(), "user_input"

    if os.path.exists("user_input.txt"):
        with open("user_input.txt", "r", encoding="utf-8") as f:
            return f.read().strip(), "user_input_txt"

    raise ValueError("No user prompt provided. Please provide --user_input, --novel_txt, or save it in user_input.txt.")


class VGoTGeminiLTXPipeline:
    def __init__(self, args):
        self.args = args
        api_key = read_api_key(args.config_path)

        self.llm = GeminiClient(api_key=api_key, model=args.gemini_llm_model)
        self.vlm = GeminiClient(api_key=api_key, model=args.gemini_vlm_model)
        # 兼容你之前那版 GeminiClient：直接覆写 BASE_URL
        self.llm.BASE_URL = args.gemini_base_url.rstrip("/")
        self.vlm.BASE_URL = args.gemini_base_url.rstrip("/")

        self.image_gen = GeminiImageClient(
            api_key=api_key,
            model=args.gemini_image_model,
            base_url=args.gemini_base_url,
        )
        self.video_gen = LTX23_pipe(args)

    # =========================
    # JSON helpers
    # =========================
    @staticmethod
    def _extract_json_text(text: str) -> str:
        text = text.strip()
        if text.startswith("```"):
            m = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
            if m:
                return m.group(1).strip()

        for open_char, close_char in [("[", "]"), ("{", "}")]:
            start = text.find(open_char)
            end = text.rfind(close_char)
            if start != -1 and end != -1 and end > start:
                candidate = text[start:end + 1]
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
        max_retry: int = 3,
    ) -> Any:
        last_err = None
        current_prompt = prompt
        current_sys = system_instruction
        for _ in range(max_retry):
            try:
                text = self.llm.generate(
                    prompt=current_prompt,
                    system_instruction=current_sys,
                    temperature=temperature,
                    top_p=top_p,
                )
                return json.loads(self._extract_json_text(text))
            except Exception as e:
                last_err = e
                current_sys = "Return JSON only. Do not include markdown fences or commentary."
                current_prompt = prompt
        raise ValueError(f"Failed to parse JSON after {max_retry} tries: {last_err}")

    # =========================
    # Validation utils
    # =========================
    @staticmethod
    def check_constraint_completeness(prompt: str, film_constraints=None) -> bool:
        dimensions = ["Character:", "Background:", "Relation:", "Camera Pose:", "HDR Description:"]
        return all(dim in prompt for dim in dimensions)

    def evaluate_prompt_with_llm(self, current_prompt: str, previous_prompt: Optional[str], system_prompt_4: str) -> Tuple[bool, float, bool]:
        k_valid = self.check_constraint_completeness(current_prompt, None)
        if previous_prompt is None:
            return k_valid, 1.0, k_valid

        eval_user_prompt = f"""
Current scene description:
{current_prompt}

Previous scene description:
{previous_prompt}

Please evaluate according to the requested JSON format only.
""".strip()

        try:
            result = self._generate_json(
                prompt=eval_user_prompt,
                system_instruction=system_prompt_4,
                temperature=0.2,
                top_p=0.9,
            )
            completeness = bool(result.get("completeness", k_valid))
            coherence = float(result.get("coherence", 0.0))
            valid = completeness and coherence > 0.85
            return valid, coherence, completeness
        except Exception:
            # 评估失败时退化为仅检查完整性
            return k_valid, 0.0, k_valid

    # =========================
    # Original prompts (kept unchanged)
    # =========================
    def get_system_prompts(self, avatar_paths):
        args = self.args
        num_shot = args.num_shot

        system_prompt_1 = f"""You are a professional screenwriter and narrative expert who needs to transform the user's brief request into {num_shot} short "shot descriptions".
    
    Each description should be just one sentence, but should vividly describe a scene, including details of scene settings, objects, and emotional tone.
    
    These {num_shot} shots should form a coherent narrative, maintaining stable protagonists, and showcasing naturally changing scenes throughout the story.
    Include descriptive elements of lighting, emotion, and environment to make each scene cinematic.
    
    The user has requested a story about: "{args.user_input}"
    
    [!!!Try to build a coherent main plot with stable characters and scenes that evolve logically.]
    [!!!Ensure the narrative is logically sound, showing appropriate character and plot development.]"""

        # 原版逻辑保留
        num_stages = min(10, max(6, num_shot // 5))
        if getattr(args, "force_legacy_num_stages", 0):
            num_stages = min(6, max(3, num_shot // 5))

        system_prompt_2 = f"""You are a professional character concept artist and fashion designer. You have received a narrative with {num_shot} short shot descriptions.
    
    Based on the user prompt: "{args.user_input}"
    
    You need to create avatar images for main characters in {num_stages} different stages or appearances throughout the story.
    
    Please create exactly {num_stages} JSON objects, each representing a different stage/appearance. For each object:
    - "ip_image_path": Use the format "{args.prompt_path}/avatar_{args.story_name}_<stage>.jpg", replacing <stage> with a descriptive word for the stage/appearance.
    - "prompt": A multi-line string describing the character from five angles:
    - Character: Appearance, age, clothing, facial expression, etc.
    - Background: Scene and environment surrounding the character.
    - Relation: Character's relationship with the environment, emotions, or others at that stage.
    - Camera Pose: Cinematic angle and composition.
    - HDR Description: Lighting, atmosphere, and visual quality, preferably high-detail (e.g., 8K HDR).
    
    [!!!Stay consistent with the narrative, choosing details that reflect character development, and ensure each prompt is detailed and visually compelling.]
    [!!!Be creative but also ensure visual consistency across related images.]
    
    Output a JSON array of these {num_stages} objects.
    """

        system_prompt_3 = f"""You are now a film director and image curator. You have {num_shot} short shot descriptions for a story based on: "{args.user_input}"
    
    You also have a JSON array containing {num_stages} avatar image objects (from avatar_prompt.json) representing different characters or stages, with these paths:
    {avatar_paths}
    
    Your task:
    1. Read the {num_shot} short shot descriptions.
    2. Assign these avatar image paths to the {num_shot} shots, distributing them appropriately based on the narrative.
    
    Distribute these avatar paths across the {num_shot} shots logically, ensuring narrative consistency.
    
    For each shot, create a JSON object:
    [
    {{
        "ip_image_path": "<assigned avatar path for this shot>",
        "prompt": "Character:..., Background:..., Relation:..., Camera Pose:..., HDR Description:..."
    }}
    ]
    
    The "prompt" should expand the original one-sentence shot description into a detailed, cinematic scene description.
    
    [!!!Descriptions should be clear, detailed, faithful to the short shot description, and maintain visual and narrative consistency.]
    [!!!Reply with JSON content only]
    """

        system_prompt_4 = """Evaluate the provided scene description. Check if it includes all five key dimensions:
    1. Character: Character's appearance, age, clothing, facial expression, etc.
    2. Background: Scene background and environment.
    3. Relation: Character's relationship with environment, emotions, or others.
    4. Camera Pose: Cinematic angle and composition.
    5. HDR Description: Lighting, atmosphere, and visual quality.
    
    If any dimension is missing, return "incomplete". Otherwise, evaluate narrative coherence, considering logical transitions between scenes and character development.
    
    Output format:
    {
        "completeness": true/false,
        "missing_dimensions": ["dimension1", "dimension2", ...],
        "coherence": float (0-1),
        "improvement_suggestions": "specific suggestions..."
    }
    """

        return system_prompt_1, system_prompt_2, system_prompt_3, system_prompt_4

    # =========================
    # LLM story preparation
    # =========================
    def prepare_story_source(self, raw_story_text: str) -> str:
        if len(raw_story_text) < 3500:
            return raw_story_text

        prompt = f"""
You are adapting a novel into a cinematic multi-shot video.

Please compress the following novel into a compact adaptation package:
1. A 1-2 sentence logline
2. A concise synopsis
3. Main characters with visual traits
4. Key events in chronological order
5. A clean cinematic planning summary for {self.args.num_shot} shots

Return plain text only.

Novel:
{raw_story_text}
"""
        return self.llm.generate(prompt=prompt, temperature=0.4, top_p=0.9).strip()

    def extract_story_name(self, user_input: str) -> str:
        prompt = (
            "Create a short, concise title (1-3 words) for a story with this description, using only alphanumeric characters and underscores: "
            f"'{user_input}'"
        )
        story_name = self.llm.generate(
            prompt=prompt,
            system_instruction="You are a helpful assistant that creates concise story titles.",
            temperature=0.7,
            top_p=0.95,
        ).strip()
        return slugify(story_name)

    def infer_story_type(self, story_user_prompt: str) -> str:
        story_type_prompt = (
            f"Based on this story description: '{story_user_prompt}', classify it as one of: '1' (character life story), "
            "'2' (multi-character adventure), or '3' (flexible narrative like a short event). "
            "Just respond with the number 1, 2, or 3."
        )
        response = self.llm.generate(
            prompt=story_type_prompt,
            system_instruction="You are a helpful classification assistant.",
            temperature=0.3,
            top_p=0.9,
        ).strip()
        return response if response in {"1", "2", "3"} else "3"

    def generate_short_shot_descriptions(self, system_prompt_1: str, story_user_prompt: str, short_desc_path: str):
        text = self.llm.generate(
            prompt=story_user_prompt,
            system_instruction=system_prompt_1,
            temperature=0.2,
            top_p=0.9,
        ).strip()

        shots = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(shots) != self.args.num_shot:
            strict_prompt = f"Return exactly {self.args.num_shot} one-sentence shot descriptions as a JSON array of strings. Story: {story_user_prompt}"
            arr = self._generate_json(prompt=strict_prompt, temperature=0.2, top_p=0.9)
            if not isinstance(arr, list):
                raise ValueError("Failed to generate short shot descriptions as JSON array.")
            shots = [str(x).strip() for x in arr[: self.args.num_shot]]
            text = "\n".join(shots)

        with open(short_desc_path, 'w', encoding='utf-8') as result_file:
            result_file.write(text)
        print(f"Generated {self.args.num_shot} short shot descriptions saved to {short_desc_path}")
        return text

    def generate_avatar_prompt(self, system_prompt_2: str, short_desc_path: str, avatar_prompt_path: str, num_stages: int):
        with open(short_desc_path, 'r', encoding='utf-8') as f:
            short_descriptions_for_avatar = f.read().strip()

        avatar_prompt_content = self._generate_json(
            prompt=short_descriptions_for_avatar,
            system_instruction=system_prompt_2,
            temperature=0.2,
            top_p=0.9,
        )

        if not isinstance(avatar_prompt_content, list):
            raise ValueError("Avatar prompt generation failed: expected a JSON array.")

        cleaned = []
        for idx, item in enumerate(avatar_prompt_content):
            if not isinstance(item, dict):
                continue
            ip_path = str(item.get("ip_image_path", f"{self.args.prompt_path}/avatar_{self.args.story_name}_{idx}.jpg"))
            prompt = str(item.get("prompt", "")).strip()
            if not prompt:
                continue
            cleaned.append({"ip_image_path": ip_path, "prompt": prompt})

        if len(cleaned) < min(1, num_stages):
            raise ValueError("Avatar prompt generation failed: no valid avatar items.")

        save_json(cleaned, avatar_prompt_path)
        print(f"Generated {len(cleaned)} avatar prompts saved to {avatar_prompt_path}")
        return cleaned

    def generate_image_prompt_pairs_with_validation(self, system_prompts, short_desc_path, image_prompt_pairs_path):
        system_prompt_3, system_prompt_4 = system_prompts[2], system_prompts[3]
        with open(short_desc_path, 'r', encoding='utf-8') as f:
            short_descriptions = f.read().strip()

        image_prompt_pairs = self._generate_json(
            prompt=short_descriptions,
            system_instruction=system_prompt_3,
            temperature=0.7,
            top_p=0.95,
        )

        if not isinstance(image_prompt_pairs, list):
            raise ValueError("image_prompt_pairs generation failed: expected a JSON array.")

        validated_pairs = []
        previous_prompt = None
        for i, pair in enumerate(image_prompt_pairs[: self.args.num_shot]):
            if not isinstance(pair, dict):
                continue
            ip_image_path = str(pair.get("ip_image_path", "")).strip()
            prompt = str(pair.get("prompt", "")).strip()
            if not prompt:
                continue

            valid, coherence, k_valid = self.evaluate_prompt_with_llm(prompt, previous_prompt, system_prompt_4)
            retry_count = 0
            while (not valid or not k_valid) and retry_count < 3:
                print(f"Shot {i+1} validation failed: Completeness={k_valid}, Coherence={coherence:.2f}")
                correction_prompt = f"""Please modify the following scene description to ensure it includes all five key dimensions (Character, Background, Relation, Camera Pose, HDR Description) and maintains narrative coherence with the previous scene:

Original description:
{prompt}

Previous scene description:
{previous_prompt if previous_prompt else '(This is the first scene)'}

The modified description should be more detailed, maintain narrative coherence, and include all five dimensions."""

                corrected_prompt = self.llm.generate(
                    prompt=correction_prompt,
                    system_instruction="You are a professional film screenwriter and director skilled at creating coherent and detailed scene descriptions.",
                    temperature=0.5,
                    top_p=0.95,
                ).strip()

                prompt = corrected_prompt
                valid, coherence, k_valid = self.evaluate_prompt_with_llm(prompt, previous_prompt, system_prompt_4)
                retry_count += 1

            validated_pairs.append({
                "ip_image_path": ip_image_path,
                "prompt": prompt,
            })
            previous_prompt = prompt

        if len(validated_pairs) < self.args.num_shot:
            raise ValueError(f"Validated image prompt pairs are insufficient: {len(validated_pairs)} / {self.args.num_shot}")

        save_json(validated_pairs, image_prompt_pairs_path)
        print(f"Validated image-prompt pairs saved to {image_prompt_pairs_path}")
        return validated_pairs

    def depart_script_generation(self):
        raw_story_text, input_mode = load_story_input(self.args)
        story_user_prompt = self.prepare_story_source(raw_story_text)
        self.args.user_input = story_user_prompt

        if not self.args.story_name:
            self.args.story_name = self.extract_story_name(story_user_prompt)
            print(f"Generated story name: {self.args.story_name}")

        if self.args.story_type:
            story_type = self.args.story_type
        else:
            story_type = self.infer_story_type(story_user_prompt)
            print(f"Inferred story type: {story_type}")
        self.args.story_type = story_type

        result_dir = self.args.base_path
        os.makedirs(result_dir, exist_ok=True)
        self.args.prompt_path = result_dir

        num_stages = min(10, max(6, self.args.num_shot // 5))
        if getattr(self.args, "force_legacy_num_stages", 0):
            num_stages = min(6, max(3, self.args.num_shot // 5))

        system_prompts = self.get_system_prompts(None)
        system_prompt_1, system_prompt_2 = system_prompts[0], system_prompts[1]

        short_desc_path = os.path.join(result_dir, 'short_shot_description.txt')
        self.generate_short_shot_descriptions(system_prompt_1, story_user_prompt, short_desc_path)

        self.args.avatar_json_path = os.path.join(result_dir, 'avatar_prompt.json')
        avatar_data = self.generate_avatar_prompt(system_prompt_2, short_desc_path, self.args.avatar_json_path, num_stages)
        avatar_paths = [item['ip_image_path'] for item in avatar_data]

        system_prompts = self.get_system_prompts(avatar_paths)
        self.args.keyframe_json_path = os.path.join(result_dir, 'image_prompt_pairs.json')
        self.generate_image_prompt_pairs_with_validation(system_prompts, short_desc_path, self.args.keyframe_json_path)

        # 保存压缩后的 story source，便于排查
        with open(os.path.join(result_dir, 'adapted_story_source.txt'), 'w', encoding='utf-8') as f:
            f.write(story_user_prompt)

        return short_desc_path

    # =========================
    # Image / video generation
    # =========================
    def _normalize_paths(self):
        if self.args.story_name:
            base_path = f"{self.args.base_path}/seed{self.args.seed}/story_type{self.args.story_type}/{self.args.story_name}"
            self.args.base_path = base_path
            self.args.prompt_path = base_path
            self.args.avatar_json_path = os.path.join(base_path, 'avatar_prompt.json')
            self.args.keyframe_json_path = os.path.join(base_path, 'image_prompt_pairs.json')
            self.args.keyframe_path = os.path.join(base_path, 'KeyFrames')
            self.args.shot_save_path = os.path.join(base_path, 'Shot_Videos')
            os.makedirs(base_path, exist_ok=True)
            os.makedirs(self.args.keyframe_path, exist_ok=True)
            os.makedirs(self.args.shot_save_path, exist_ok=True)

    def _fix_avatar_path(self, ip_path: str) -> str:
        p = Path(ip_path)
        if p.is_absolute():
            return str(p)
        target = Path(self.args.prompt_path) / p.name
        return str(target.resolve())

    def avatar_generation(self):
        image_prompt_dict = load_json(self.args.avatar_json_path)
        for idx, item in enumerate(image_prompt_dict):
            ip_image_path = self._fix_avatar_path(item['ip_image_path'])
            prompt = item['prompt']
            item['ip_image_path'] = ip_image_path
            Path(ip_image_path).parent.mkdir(parents=True, exist_ok=True)
            self.image_gen.generate_image(
                prompt=prompt,
                output_path=ip_image_path,
                reference_image=None,
            )
            print(f"idx {idx}: Image saved to {ip_image_path}")
        save_json(image_prompt_dict, self.args.avatar_json_path)

    def keyframe_generation(self):
        image_prompt_dict = load_json(self.args.keyframe_json_path)
        os.makedirs(self.args.keyframe_path, exist_ok=True)

        for idx, item in enumerate(image_prompt_dict):
            ip_img_path = self._fix_avatar_path(item['ip_image_path'])
            prompt = item['prompt']
            out_path = f'{self.args.keyframe_path}/sample_ip_{idx}.jpg'
            self.image_gen.generate_image(
                prompt=prompt,
                output_path=out_path,
                reference_image=ip_img_path if os.path.exists(ip_img_path) else None,
                reference_mime_type="image/png" if ip_img_path.lower().endswith(".png") else "image/jpeg",
            )
            print(f"Image saved: {out_path}")

    @staticmethod
    def make_video_prompt(scene_prompt: str) -> str:
        return (
            "Generate a cinematic realistic video shot. "
            "The video must begin from the provided first frame and preserve identity, clothes, style and environment consistency. "
            "Allow natural motion, subtle camera movement, realistic detail and smooth action progression. "
            f"Scene description: {scene_prompt}"
        )

    def generate_shots(self, short_desc_path: str):
        image_prompt_dict = load_json(self.args.keyframe_json_path)
        fakedir_separate = os.path.join(self.args.shot_save_path, "samples_separate")
        os.makedirs(fakedir_separate, exist_ok=True)

        for idx, item in enumerate(image_prompt_dict):
            keyframe_path = os.path.join(self.args.keyframe_path, f"sample_ip_{idx}.jpg")
            if not os.path.exists(keyframe_path):
                raise FileNotFoundError(f"Missing keyframe image: {keyframe_path}")
            output_video = os.path.join(fakedir_separate, f"shot_{idx:03d}.mp4")
            prompt = self.make_video_prompt(item['prompt'])
            self.video_gen.predict(
                prompt=prompt,
                image_path=keyframe_path,
                video_save_path=output_video,
                size=(self.args.width, self.args.height),
            )
            print(f"Saved shot video: {output_video}")

        # 拼接 final video
        videos = sorted(Path(fakedir_separate).glob("shot_*.mp4"))
        if videos:
            list_path = Path(fakedir_separate) / "concat_list.txt"
            list_path.write_text("\n".join([f"file '{v.resolve()}'" for v in videos]), encoding="utf-8")
            final_path = Path(self.args.shot_save_path) / "final_output.mp4"
            cmd = [
                "ffmpeg", "-y", "-f", "concat", "-safe", "0",
                "-i", str(list_path), "-c", "copy", str(final_path)
            ]
            try:
                subprocess.run(cmd, check=True)
            except Exception:
                cmd = [
                    "ffmpeg", "-y", "-f", "concat", "-safe", "0",
                    "-i", str(list_path), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(final_path)
                ]
                subprocess.run(cmd, check=True)
            print(f"Saved in {self.args.shot_save_path}")

    def check_existing_prompts(self, path):
        required_files = ['avatar_prompt.json', 'image_prompt_pairs.json', 'short_shot_description.txt']
        return all(os.path.exists(os.path.join(path, f)) for f in required_files)

    def main(self):
        if self.args.story_name and not self.args.keyframe_path:
            self.args.keyframe_path = f"KeyFrames/{self.args.story_name}"
        if self.args.story_name and not self.args.shot_save_path:
            self.args.shot_save_path = f"Shot_Videos/{self.args.story_name}"

        if self.args.keyframe_path:
            os.makedirs(self.args.keyframe_path, exist_ok=True)
        if self.args.shot_save_path:
            os.makedirs(self.args.shot_save_path, exist_ok=True)

        if self.args.use_exist_prompt:
            if not self.check_existing_prompts(self.args.use_exist_prompt):
                raise FileNotFoundError(f"Missing required files in {self.args.use_exist_prompt}")
            self.args.prompt_path = self.args.use_exist_prompt
            self.args.avatar_json_path = os.path.join(self.args.use_exist_prompt, 'avatar_prompt.json')
            self.args.keyframe_json_path = os.path.join(self.args.use_exist_prompt, 'image_prompt_pairs.json')
            self.args.keyframe_path = os.path.join(self.args.use_exist_prompt, 'KeyFrames')
            self.args.shot_save_path = os.path.join(self.args.use_exist_prompt, 'Shot_Videos')
            short_desc_path = os.path.join(self.args.use_exist_prompt, 'short_shot_description.txt')
        else:
            # 先根据 story_name / story_type 规范路径
            raw_story_text, _ = load_story_input(self.args)
            if not self.args.story_name:
                self.args.story_name = self.extract_story_name(self.prepare_story_source(raw_story_text))
            if not self.args.story_type:
                self.args.story_type = self.infer_story_type(self.prepare_story_source(raw_story_text))
            self._normalize_paths()
            short_desc_path = self.depart_script_generation()
            print("Script generation completed successfully!")
            print(f"Generated {self.args.num_shot} shots for story: {self.args.story_name}")

        self.avatar_generation()
        print(f"Avatar generation completed successfully!, saved to {self.args.avatar_json_path}")
        self.keyframe_generation()
        print(f"Keyframe generation completed successfully!, saved to {self.args.keyframe_json_path}")
        print("Cross shot propagation completed successfully!")
        self.generate_shots(short_desc_path)


def parse_args():
    parser = argparse.ArgumentParser(description="VGoT Full Methods (Gemini + Gemini Flash Image + LTX)")
    parser.add_argument('--user_input', type=str, default=None, help='User input prompt.')
    parser.add_argument('--novel_txt', type=str, default=None, help='Optional novel txt input.')
    parser.add_argument('--story_name', type=str, default="", help='Name of the story to generate. If empty, will be extracted from user input.')
    parser.add_argument('--num_shot', type=int, default=30, help='Number of shots to generate.')
    parser.add_argument('--story_type', type=str, default=None, help='Type of story: 1 (character life), 2 (multi-character), 3 (flexible)')
    parser.add_argument('--avatar_json_path', type=str, default=None, help='Path to the JSON file with image-path and prompt pairs.')
    parser.add_argument('--keyframe_json_path', type=str, default=None, help='Path to the JSON file with image-path and prompt pairs.')
    parser.add_argument('--keyframe_path', type=str, default=None, help='Directory to save the generated images.')
    parser.add_argument('--prompt_path', type=str, default=None, help='Directory to save the generated shots.')
    parser.add_argument('--seed', type=int, default=3407, help='Random seed')
    parser.add_argument('--use_exist_prompt', type=str, default=None, help='Path to existing prompts. If provided, script generation will be skipped.')
    parser.add_argument('--base_path', type=str, default='asset', help='base path')
    parser.add_argument('--shot_save_path', type=str, default=None, help='results saving path')
    parser.add_argument('--height', type=int, default=576, help='image height, in pixel space')
    parser.add_argument('--width', type=int, default=1024, help='image width, in pixel space')

    parser.add_argument('--config_path', type=str, default='configs/config.txt')
    parser.add_argument('--gemini_base_url', type=str, default='https://api.qingyuntop.top')
    parser.add_argument('--gemini_llm_model', type=str, default='gemini-2.5-pro')
    parser.add_argument('--gemini_vlm_model', type=str, default='gemini-2.5-pro')
    parser.add_argument('--gemini_image_model', type=str, default='gemini-3.1-flash-image')

    parser.add_argument('--ltx_python', type=str, default='/home/dancer/pro/novel2film/LTX-2/.venv/bin/python')
    parser.add_argument('--ltx_workdir', type=str, default='/home/dancer/pro/novel2film/LTX-2')
    parser.add_argument('--ltx_checkpoint_path', type=str, default='/home/dancer/pro/novel2film/MovieAgent-main/movie_agent/weight/LTX2.3/ltx-2.3-22b-dev.safetensors')
    parser.add_argument('--ltx_distilled_lora_path', type=str, default='/home/dancer/pro/novel2film/MovieAgent-main/movie_agent/weight/LTX2.3/ltx-2.3-22b-distilled-lora-384.safetensors')
    parser.add_argument('--ltx_spatial_upscaler_path', type=str, default='/home/dancer/pro/novel2film/MovieAgent-main/movie_agent/weight/LTX2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors')
    parser.add_argument('--ltx_gemma_root', type=str, default='/home/dancer/pro/novel2film/MovieAgent-main/movie_agent/weight/Gamma3')
    parser.add_argument('--ltx_cuda_visible_devices', type=str, default='1,2,3')
    parser.add_argument('--ltx_pipeline_module', type=str, default='ltx_pipelines.ti2vid_two_stages')
    parser.add_argument('--ltx_image_start_frame', type=str, default='0')
    parser.add_argument('--ltx_image_strength', type=str, default='1.0')
    parser.add_argument('--ltx_num_frames', type=str, default='33')
    parser.add_argument('--ltx_max_batch_size', type=str, default='1')
    parser.add_argument('--ltx_streaming_prefetch_count', type=str, default='1')

    parser.add_argument('--force_legacy_num_stages', type=int, default=0, help='1 to use original 3~6 stage count, 0 to keep the current 6~10 logic.')
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.use_exist_prompt and not args.user_input and not args.novel_txt:
        raise ValueError('No user prompt provided. Please provide a user prompt with --user_input, --novel_txt or save it in user_input.txt.')
    pipeline = VGoTGeminiLTXPipeline(args)
    pipeline.main()


if __name__ == '__main__':
    main()
