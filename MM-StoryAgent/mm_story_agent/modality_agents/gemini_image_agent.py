import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

from mm_story_agent.base import register_tool, init_tool_instance
from mm_story_agent.prompts_en import (
    role_extract_system,
    role_review_system,
    story_to_image_reviser_system,
    story_to_image_review_system,
)

from .gemini_image_pipe import GeminiImage_pipe


def _clean_json_text(text: str) -> str:
    text = text.strip()

    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.S)
    if m:
        return m.group(1).strip()

    l = text.find("{")
    r = text.rfind("}")
    if l != -1 and r != -1 and r > l:
        return text[l:r + 1].strip()

    return text


def _is_check_passed(text: str) -> bool:
    if not text:
        return False
    return "check passed" in text.lower()


@register_tool("gemini_flash_image_t2i")
class GeminiFlashImageAgent:
    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.num_turns = cfg.get("num_turns", 3)
        self.llm_type = cfg.get("llm", "qwen")

        args = SimpleNamespace(
            gemini_image_model=cfg.get("model_name", "gemini-3.1-flash-image-preview")
        )
        self.gemini_pipe = GeminiImage_pipe(args=args, device=cfg.get("device", "cuda"))

    def _build_llm(self, system_prompt: str):
        return init_tool_instance({
            "tool": self.llm_type,
            "cfg": {
                "system_prompt": system_prompt
            }
        })

    def extract_role_from_story(self, pages: List[str]) -> Dict[str, str]:
        story_content = "\n".join(pages)

        reviser = self._build_llm(role_extract_system)
        reviewer = self._build_llm(role_review_system)

        previous_result = {}
        suggestions = ""

        for _ in range(self.num_turns):
            prompt = json.dumps({
                "story_content": story_content,
                "previous_result": previous_result,
                "improvement_suggestions": suggestions,
            }, ensure_ascii=False)

            result, _ = reviser.call(prompt, temperature=0.4)
            result = _clean_json_text(result)

            try:
                role_dict = json.loads(result)
                if not isinstance(role_dict, dict):
                    role_dict = {}
            except Exception:
                role_dict = {}

            review_prompt = json.dumps({
                "story_content": story_content,
                "role_descriptions": role_dict,
            }, ensure_ascii=False)

            review_result, review_success = reviewer.call(
                review_prompt,
                temperature=0.2,
                success_check_fn=_is_check_passed,
            )

            previous_result = role_dict
            suggestions = review_result

            if review_success or _is_check_passed(review_result):
                break

        return previous_result

    def generate_image_prompt_from_story(self, pages: List[str]) -> List[str]:
        all_pages = pages
        results = []

        for page in pages:
            reviser = self._build_llm(story_to_image_reviser_system)
            reviewer = self._build_llm(story_to_image_review_system)

            previous_result = ""
            suggestions = ""

            for _ in range(self.num_turns):
                prompt = json.dumps({
                    "all_pages": all_pages,
                    "current_page": page,
                    "previous_result": previous_result,
                    "improvement_suggestions": suggestions,
                }, ensure_ascii=False)

                image_prompt, _ = reviser.call(prompt, temperature=0.5)

                review_prompt = json.dumps({
                    "all_pages": all_pages,
                    "current_page": page,
                    "image_description": image_prompt,
                }, ensure_ascii=False)

                review_result, review_success = reviewer.call(
                    review_prompt,
                    temperature=0.2,
                    success_check_fn=_is_check_passed,
                )

                previous_result = image_prompt
                suggestions = review_result

                if review_success or _is_check_passed(review_result):
                    break

            results.append(previous_result)

        return results

    def call(self, params: Dict):
        import json
        from pathlib import Path

        pages: List[str] = params["pages"]
        save_path = Path(params["save_path"])
        save_path.mkdir(parents=True, exist_ok=True)

        skip_existing = self.cfg.get("skip_existing", True)
        style_prompt = self.cfg.get("style_prompt", "").strip()

        role_dict_path = save_path / "role_dict.json"
        prompts_path = save_path / "image_prompts_with_role_desc.json"

        # --------------------------------------------------
        # 1. 如果已有 prompts / role_dict，就直接复用
        # --------------------------------------------------
        if skip_existing and role_dict_path.exists() and prompts_path.exists():
            with open(role_dict_path, "r", encoding="utf-8") as f:
                role_dict = json.load(f)
            with open(prompts_path, "r", encoding="utf-8") as f:
                image_prompts_with_role_desc = json.load(f)
            print(f"[INFO] reuse existing role/prompt cache from {save_path}")
        else:
            role_dict = self.extract_role_from_story(pages)
            image_prompts = self.generate_image_prompt_from_story(pages)

            image_prompts_with_role_desc = []
            for image_prompt in image_prompts:
                cur_prompt = image_prompt
                for role, role_desc in role_dict.items():
                    if role in cur_prompt:
                        cur_prompt = cur_prompt.replace(role, role_desc)

                # 在最终 prompt 上强行追加统一风格要求
                if style_prompt:
                    cur_prompt = (
                        f"{cur_prompt}\n\n"
                        f"Global visual style requirement: {style_prompt}"
                    )

                image_prompts_with_role_desc.append(cur_prompt)

            with open(role_dict_path, "w", encoding="utf-8") as f:
                json.dump(role_dict, f, ensure_ascii=False, indent=2)

            with open(prompts_path, "w", encoding="utf-8") as f:
                json.dump(image_prompts_with_role_desc, f, ensure_ascii=False, indent=2)

        generation_results = []
        width = self.cfg.get("width", 1024)
        height = self.cfg.get("height", 512)
        base_seed = params.get("seed", 0)

        # --------------------------------------------------
        # 2. 对每一页图片做断点续跑：已存在就跳过，不存在才生成
        # --------------------------------------------------
        for idx, prompt in enumerate(image_prompts_with_role_desc):
            save_name = save_path / f"p{idx + 1}.png"

            if skip_existing and save_name.exists():
                print(f"[INFO] skip existing image: {save_name}")
                generation_results.append(str(save_name))
                continue

            self.gemini_pipe.predict(
                prompt=prompt,
                refer_images=[],
                character_box=None,
                save_name=str(save_name),
                size=(width, height),
                seed=base_seed + idx,
            )

            generation_results.append(str(save_name))

        return {
            "prompts": image_prompts_with_role_desc,
            "generation_results": generation_results,
        }

    # def call(self, params: Dict):
    #     import json
    #     from pathlib import Path

    #     pages: List[str] = params["pages"]
    #     save_path = Path(params["save_path"])
    #     save_path.mkdir(parents=True, exist_ok=True)

    #     skip_existing = self.cfg.get("skip_existing", True)

    #     role_dict_path = save_path / "role_dict.json"
    #     prompts_path = save_path / "image_prompts_with_role_desc.json"

    #     # --------------------------------------------------
    #     # 1. 如果已有 prompts / role_dict，就直接复用，避免再次调 Gemini 2.5 Pro
    #     # --------------------------------------------------
    #     if skip_existing and role_dict_path.exists() and prompts_path.exists():
    #         with open(role_dict_path, "r", encoding="utf-8") as f:
    #             role_dict = json.load(f)
    #         with open(prompts_path, "r", encoding="utf-8") as f:
    #             image_prompts_with_role_desc = json.load(f)
    #         print(f"[INFO] reuse existing role/prompt cache from {save_path}")
    #     else:
    #         role_dict = self.extract_role_from_story(pages)
    #         image_prompts = self.generate_image_prompt_from_story(pages)

    #         image_prompts_with_role_desc = []
    #         for image_prompt in image_prompts:
    #             cur_prompt = image_prompt
    #             for role, role_desc in role_dict.items():
    #                 if role in cur_prompt:
    #                     cur_prompt = cur_prompt.replace(role, role_desc)
    #             image_prompts_with_role_desc.append(cur_prompt)

    #         with open(role_dict_path, "w", encoding="utf-8") as f:
    #             json.dump(role_dict, f, ensure_ascii=False, indent=2)

    #         with open(prompts_path, "w", encoding="utf-8") as f:
    #             json.dump(image_prompts_with_role_desc, f, ensure_ascii=False, indent=2)

    #     generation_results = []
    #     width = self.cfg.get("width", 1024)
    #     height = self.cfg.get("height", 512)
    #     base_seed = params.get("seed", 0)

        # --------------------------------------------------
        # 2. 对每一页图片做断点续跑：已存在就跳过，不存在才生成
        # --------------------------------------------------
        for idx, prompt in enumerate(image_prompts_with_role_desc):
            save_name = save_path / f"p{idx + 1}.png"

            if skip_existing and save_name.exists():
                print(f"[INFO] skip existing image: {save_name}")
                generation_results.append(str(save_name))
                continue

            self.gemini_pipe.predict(
                prompt=prompt,
                refer_images=[],
                character_box=None,
                save_name=str(save_name),
                size=(width, height),
                seed=base_seed + idx,
            )

            generation_results.append(str(save_name))

        return {
            "prompts": image_prompts_with_role_desc,
            "generation_results": generation_results,
        }

    # def call(self, params: Dict):
    #     pages: List[str] = params["pages"]
    #     save_path = Path(params["save_path"])
    #     save_path.mkdir(parents=True, exist_ok=True)

    #     role_dict = self.extract_role_from_story(pages)
    #     image_prompts = self.generate_image_prompt_from_story(pages)

    #     image_prompts_with_role_desc = []
    #     for image_prompt in image_prompts:
    #         cur_prompt = image_prompt
    #         for role, role_desc in role_dict.items():
    #             if role in cur_prompt:
    #                 cur_prompt = cur_prompt.replace(role, role_desc)
    #         image_prompts_with_role_desc.append(cur_prompt)

    #     generation_results = []
    #     width = self.cfg.get("width", 1024)
    #     height = self.cfg.get("height", 512)
    #     base_seed = params.get("seed", 0)

    #     for idx, prompt in enumerate(image_prompts_with_role_desc):
    #         save_name = str(save_path / f"p{idx + 1}.png")

    #         self.gemini_pipe.predict(
    #             prompt=prompt,
    #             refer_images=[],
    #             character_box=None,
    #             save_name=save_name,
    #             size=(width, height),
    #             seed=base_seed + idx,
    #         )

    #         generation_results.append(save_name)

    #     return {
    #         "prompts": image_prompts_with_role_desc,
    #         "generation_results": generation_results,
    #     }