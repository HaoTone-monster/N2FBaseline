import os
import json
import base64
import pathlib
import requests
from typing import Dict, Any, List, Optional


API_BASE = "https://api.zhizengzeng.com/google/v1beta/models/gemini-2.5-flash-image:generateContent"
MODEL_NAME = "gemini-2.5-flash-image"
OUTPUT_DIR = "time_knot_characters"


# ============================================================
# 角色设定说明
# ============================================================
# 目标：
# 1. 为《光阴的结》中的所有主要/实际出场人物生成角色参考图
# 2. 风格统一，适合后续拿去做 NanoBanana / Nanobanana 的角色参考
# 3. 林远拆分为童年 / 青年 / 中年 / 老年四个阶段，保证同一角色跨年龄一致性
# ============================================================

STYLE_BLOCK = (
    "Style: animated feature film character design sheet, Chinese literary cinema feeling, must be anime style"
    "semi-realistic animation, highly detailed face, expressive eyes, natural facial structure, "
    "consistent identity design, Chinese mainland small-town realism, warm and nostalgic atmosphere. "
    "Camera: 85mm portrait lens, shallow depth of field. "
    "Lighting: soft natural light, gentle cinematic contrast. "
    "Background: simple neutral background or softly blurred old Chinese courtyard atmosphere. "
    "Negative: no photorealistic live-action, no anime, no cartoon exaggeration, no painting texture, "
    "no CGI plastic look, no 3D render look, no deformed hands, no duplicate face, no extra limbs."
)


CHARACTER_PROMPTS = {
    "linyuan_child": (
        "Character design portrait of young child Lin Yuan from the Chinese literary story 'The Knot of Time'. "
        "Chinese village boy, around 6 to 8 years old, slim and lively, bright curious eyes, sun-kissed skin, "
        "simple short black hair, wearing an old simple rural Chinese shirt or child clothing from an earlier era. "
        "He should feel innocent, energetic, warm, curious, and deeply attached to his home courtyard and the old pagoda tree. "
        "Visual feeling: a child standing under blooming pagoda flowers, reaching upward with joy and wonder. "
        "Facial identity notes: this child should be clearly the younger version of Lin Yuan. "
        + STYLE_BLOCK
    ),

    "linyuan_youth": (
        "Character design portrait of young adult Lin Yuan from the Chinese literary story 'The Knot of Time'. "
        "Chinese male, around 18 to 22 years old, from a rural northern Chinese town. "
        "Slim build, honest and restrained face, clear eyes, slightly sun-browned skin, simple short black hair, "
        "plain old-fashioned shirt or modest summer clothing. "
        "He carries the feeling of a village youth about to leave home for university, "
        "with hope, ambition, tenderness, and hidden reluctance. "
        "He should feel sincere, hardworking, observant, and emotionally deep, not fashionable, not urban elite. "
        "Facial identity notes: same core facial structure as child Lin Yuan, older and more mature. "
        + STYLE_BLOCK
    ),

    "linyuan_middle_aged": (
        "Character design portrait of middle-aged Lin Yuan from the Chinese literary story 'The Knot of Time'. "
        "Chinese male, around 38 to 45 years old, the same person as young Lin Yuan. "
        "Maintain consistent facial identity with his younger versions: same eyes, same brow line, same face structure. "
        "He now shows signs of urban work pressure and life fatigue: faint eye bags, subtle lines, restrained expression, "
        "short tidy black hair with a few gray strands, understated city office clothing. "
        "He should feel responsible, emotionally suppressed, weary, and quietly homesick. "
        "Visual feeling: a man lost between steel-and-glass city life and memory of his hometown. "
        + STYLE_BLOCK
    ),

    "linyuan_elderly": (
        "Character design portrait of elderly Lin Yuan from the Chinese literary story 'The Knot of Time'. "
        "Chinese elderly male, around 68 to 78 years old, the same person as child, youth, and middle-aged Lin Yuan. "
        "Maintain strong identity continuity: same face structure, same eyes, same calm inward temperament. "
        "Silver-gray hair, wrinkles around eyes and mouth, age spots, gentle and weathered face, peaceful expression. "
        "He should feel warm, reflective, serene, and deeply connected to memory, family, time, and the old pagoda tree. "
        "Clothing: simple clean old-age Chinese home clothing. "
        + STYLE_BLOCK
    ),

    "mother": (
        "Character design portrait of Lin Yuan's mother from the Chinese literary story 'The Knot of Time'. "
        "Older Chinese rural woman, around 50 to 65 years old in the main memory period. "
        "Thin and slightly worn face, kind eyes, patient expression, hardworking hands, tied-back dark hair with some gray strands, "
        "modest plain household clothing from an ordinary northern Chinese family. "
        "She should feel warm, practical, gentle, and quietly loving. "
        "Visual feeling: a mother standing beneath a pagoda tree, shaking down blossoms for her child. "
        + STYLE_BLOCK
    ),

    "father": (
        "Character design portrait of Lin Yuan's father from the Chinese literary story 'The Knot of Time'. "
        "Older Chinese rural man, around 55 to 70 years old. "
        "Weathered face, darkened skin from long outdoor labor, strong cheekbones, rough hands, short graying hair, "
        "simple old rural clothing, stern exterior with hidden tenderness. "
        "He should feel taciturn, responsible, old-fashioned, resilient, and dignified in hardship. "
        "Visual feeling: a father in the courtyard shadow, sending his son away while suppressing emotion. "
        + STYLE_BLOCK
    ),

    "zhang_zong": (
        "Character design portrait of Zhang Zong from the Chinese literary story 'The Knot of Time'. "
        "Chinese male office manager or department leader, around 40 to 50 years old. "
        "Neat appearance, composed but demanding temperament, clean haircut, business shirt or formal office wear. "
        "He should feel efficient, authoritative, deadline-driven, and representative of urban workplace pressure. "
        "Do not make him villainous; he is a realistic professional superior in a modern Chinese company. "
        + STYLE_BLOCK
    ),

    "lao_li": (
        "Character design portrait of Lao Li from the Chinese literary story 'The Knot of Time'. "
        "Chinese male office colleague, around 35 to 50 years old. "
        "Ordinary urban office worker appearance, practical haircut, simple shirt, slightly tired but approachable face. "
        "He should feel like a realistic coworker in a busy modern company, someone used to overtime and deadlines. "
        "Temperament: ordinary, grounded, professional, a little weary, not dramatic. "
        + STYLE_BLOCK
    ),

    "wang_bo": (
        "Character design portrait of Wang Bo from the Chinese literary story 'The Knot of Time'. "
        "Elderly Chinese man from a small town neighborhood, around 65 to 80 years old. "
        "Thin weathered face, simple old-town clothing, walking with a cane, kind but aged expression, "
        "someone who has witnessed many years of village life. "
        "He should feel familiar, neighborly, plainspoken, and touched by age and loss. "
        + STYLE_BLOCK
    ),

    "grandson": (
        "Character design portrait of Lin Yuan's grandson from the Chinese literary story 'The Knot of Time'. "
        "Chinese boy, around 5 to 8 years old, bright curious eyes, soft childlike facial features, neat short black hair, "
        "light everyday clothing suitable for a small-town courtyard. "
        "He should look lively, affectionate, innocent, and playful, like a child running with a paper airplane "
        "beneath an old pagoda tree in spring. "
        + STYLE_BLOCK
    ),
}


def build_request_payload(prompt: str) -> Dict[str, Any]:
    return {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ],
        "generationConfig": {
            "responseModalities": ["TEXT", "IMAGE"]
        }
    }


def call_gemini_image_api(api_key: str, prompt: str) -> Dict[str, Any]:
    url = f"{API_BASE}?key={api_key}"
    headers = {"Content-Type": "application/json"}
    payload = build_request_payload(prompt)

    response = requests.post(url, headers=headers, json=payload, timeout=300)
    response.raise_for_status()
    return response.json()


def extract_images_from_response(data: Dict[str, Any]) -> List[bytes]:
    images: List[bytes] = []

    candidates = data.get("candidates", [])
    for candidate in candidates:
        content = candidate.get("content", {})
        parts = content.get("parts", [])

        for part in parts:
            inline_data = part.get("inlineData") or part.get("inline_data")
            if not inline_data:
                continue

            b64_data: Optional[str] = inline_data.get("data")
            mime_type: Optional[str] = inline_data.get("mimeType") or inline_data.get("mime_type")

            if not b64_data:
                continue

            try:
                image_bytes = base64.b64decode(b64_data)
                images.append(image_bytes)
            except Exception as e:
                print(f"[WARN] Failed to decode image data: {e}")

            if mime_type:
                print(f"[INFO] Found image mime type: {mime_type}")

    return images


def extract_texts_from_response(data: Dict[str, Any]) -> List[str]:
    texts: List[str] = []

    candidates = data.get("candidates", [])
    for candidate in candidates:
        content = candidate.get("content", {})
        parts = content.get("parts", [])

        for part in parts:
            text = part.get("text")
            if text:
                texts.append(text)

    return texts


def save_image(image_bytes: bytes, output_path: pathlib.Path) -> None:
    output_path.write_bytes(image_bytes)


def ensure_output_dir(path: str) -> pathlib.Path:
    output_dir = pathlib.Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def save_prompt_text(character_name: str, prompt: str, output_dir: pathlib.Path) -> None:
    prompt_path = output_dir / f"{character_name}_prompt.txt"
    prompt_path.write_text(prompt, encoding="utf-8")


def generate_character_image(
    api_key: str,
    character_name: str,
    prompt: str,
    output_dir: pathlib.Path
) -> None:
    print("=" * 80)
    print(f"[INFO] Generating image for: {character_name}")

    save_prompt_text(character_name, prompt, output_dir)
    result = call_gemini_image_api(api_key, prompt)

    texts = extract_texts_from_response(result)
    if texts:
        print(f"[INFO] Model text response for {character_name}:")
        for i, t in enumerate(texts, start=1):
            print(f"  [{i}] {t[:500]}")

    images = extract_images_from_response(result)
    if not images:
        debug_path = output_dir / f"{character_name}_response.json"
        debug_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[WARN] No image found for {character_name}. Raw response saved to: {debug_path}")
        return

    for idx, image_bytes in enumerate(images, start=1):
        filename = f"{character_name}.png" if len(images) == 1 else f"{character_name}_{idx}.png"
        save_path = output_dir / filename
        save_image(image_bytes, save_path)
        print(f"[OK] Saved image: {save_path}")


def main() -> None:
    api_key = "YOUR_API_KEY"
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set.\n"
            "Please run:\n"
            "export GEMINI_API_KEY='your_api_key'"
        )

    output_dir = ensure_output_dir(OUTPUT_DIR)

    all_prompt_path = output_dir / "all_character_prompts.json"
    all_prompt_path.write_text(
        json.dumps(CHARACTER_PROMPTS, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(f"[INFO] Saved prompt json: {all_prompt_path}")

    for character_name, prompt in CHARACTER_PROMPTS.items():
        try:
            generate_character_image(
                api_key=api_key,
                character_name=character_name,
                prompt=prompt,
                output_dir=output_dir
            )
        except requests.HTTPError as e:
            print(f"[ERROR] HTTP error while generating {character_name}: {e}")
            if e.response is not None:
                print(f"[ERROR] Response text: {e.response.text}")
        except Exception as e:
            print(f"[ERROR] Failed to generate {character_name}: {e}")


if __name__ == "__main__":
    main()