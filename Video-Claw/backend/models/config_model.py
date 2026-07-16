"""Central model registry for AIGC-Claw / Video-Claw.

This version is trimmed for the following backend config.yaml:
- llm / vlm / eval: gemini-3.1-pro-preview
- image_t2i / image_it2i: gemini-3.1-flash-image-preview
- video: wan2.7-r2v

Keep the model ids here exactly the same as backend/config.yaml.
"""

from __future__ import annotations

import os
import sys
from copy import deepcopy
from typing import Any, Optional

models_dir = os.path.dirname(os.path.abspath(__file__))
backend_dir = os.path.dirname(models_dir)
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)


MODEL_CONFIG: dict[str, Any] = {
    "models": {
        # ------------------------------------------------------------------
        # Gemini 3.1: text / vision language model
        # Must match config.yaml:
        #   models.llm / models.vlm / models.eval
        # ------------------------------------------------------------------
        "gemini-3.1-pro-preview": {
            "name": "Gemini 3.1 Pro Preview",
            "provider": "gemini",
            "type": ["llm", "vlm"],
            "concurrency": 10,
            "price_per_1k_input_token": 0.002,
            "price_per_1k_output_token": 0.01,
        },

        # Optional compatibility alias. You can remove this if you never use it.
        "gemini3.1flashpreview": {
            "name": "Gemini 3.1 Flash Preview",
            "provider": "gemini",
            "type": ["llm", "vlm"],
            "concurrency": 10,
            "price_per_1k_input_token": 0.002,
            "price_per_1k_output_token": 0.01,
        },

        # ------------------------------------------------------------------
        # Gemini 3.1: image generation model
        # Must match config.yaml:
        #   models.image_t2i / models.image_it2i
        # ------------------------------------------------------------------
        "gemini-3.1-flash-image-preview": {
            "name": "Gemini 3.1 Flash Image Preview",
            "provider": "gemini",
            "type": ["t2i", "i2i"],
            "concurrency": 5,
            "price_per_image": 0.2,
            "capabilities": {
                "ability_type": "image_generation",
                "ability_types": [
                    "text_to_image",
                    "image_to_image",
                    "reference_image",
                ],
                "adapter_ability_types": [
                    "text_to_image",
                    "image_to_image",
                    "reference_image",
                ],
                "input_modalities": ["text", "image"],
                "adapter_input_modalities": ["text", "image"],
                "api_contract_verified": True,
                "resolutions": ["720P", "1080P", "2K", "4K"],
                "ratios": ["16:9", "9:16", "1:1", "4:3", "3:4"],
            },
        },

        # Optional compatibility alias. You can remove this if you never use it.
        "gemini3.1imagepreview": {
            "name": "Gemini 3.1 Image Preview",
            "provider": "gemini",
            "type": ["t2i", "i2i"],
            "concurrency": 5,
            "price_per_image": 0.2,
            "capabilities": {
                "ability_type": "image_generation",
                "ability_types": [
                    "text_to_image",
                    "image_to_image",
                    "reference_image",
                ],
                "adapter_ability_types": [
                    "text_to_image",
                    "image_to_image",
                    "reference_image",
                ],
                "input_modalities": ["text", "image"],
                "adapter_input_modalities": ["text", "image"],
                "api_contract_verified": True,
                "resolutions": ["720P", "1080P", "2K", "4K"],
                "ratios": ["16:9", "9:16", "1:1", "4:3", "3:4"],
            },
        },

        # ------------------------------------------------------------------
        # Wan 2.7 R2V: reference-image-to-video
        # Must match config.yaml:
        #   models.video
        # The video adapter should pass the generated image both as:
        #   reference_images=[image_path]
        #   first_frame_url=image_path
        # ------------------------------------------------------------------
        "wan2.7-r2v": {
            "name": "Wan 2.7 R2V",
            "provider": "dashscope",
            "type": ["video"],
            "concurrency": 5,
            "price_per_second": 0.8,
            "capabilities": {
                "ability_type": "reference_to_video",
                "ability_types": [
                    "reference_to_video",
                    "digital_human",
                    "multi_character",
                    "native_audio",
                    "voice_reference",
                    "multi_shot",
                ],
                "adapter_ability_types": [
                    "reference_to_video",
                    "first_frame_i2v",
                    "digital_human",
                    "voice_reference",
                ],
                "input_modalities": ["text", "image", "audio", "video"],
                "adapter_input_modalities": ["text", "image", "audio"],
                "duration": {
                    "min": 2,
                    "max": 10,
                    "integer": True,
                    "verified": True,
                },
                "resolutions": ["720P", "1080P"],
                "ratios": ["16:9", "9:16", "1:1", "4:3", "3:4"],
                "api_contract_verified": True,
            },
        },
    }
}


def load_model_config() -> dict[str, Any]:
    return MODEL_CONFIG


def get_model_config(model: str) -> dict[str, Any]:
    """Get metadata for one model, with a loose fallback for provider aliases."""
    models = MODEL_CONFIG.get("models", {})
    if model in models:
        return models[model]

    model_lower = model.lower()
    for key, value in models.items():
        key_lower = key.lower()
        if key_lower in model_lower or model_lower in key_lower:
            return value

    return {
        "name": model,
        "provider": "unknown",
        "type": [],
        "concurrency": 3,
    }


def get_max_concurrency(model: str, enable_concurrency: bool = False) -> int:
    if not enable_concurrency:
        return 1
    return int(get_model_config(model).get("concurrency", 3))


def get_models_by_type(model_type: str) -> list[dict[str, Any]]:
    result = []
    for model_id, metadata in MODEL_CONFIG.get("models", {}).items():
        if model_type in (metadata.get("type") or []):
            result.append({"id": model_id, **metadata})
    return result


def model_records(media_type: Optional[str] = None) -> list[dict[str, Any]]:
    records = []
    for model_id, metadata in MODEL_CONFIG.get("models", {}).items():
        resolved_media_type = _resolve_media_type(metadata.get("type") or [])
        if media_type and resolved_media_type != media_type:
            continue
        if resolved_media_type not in {"image", "video"}:
            continue
        records.append(_workflow_info(model_id, metadata, resolved_media_type))
    return records


def list_api_models(
    media_type: Optional[str] = None,
    required_adapter_abilities: Optional[list[str]] = None,
    verified_only: bool = False,
) -> list[dict[str, Any]]:
    records = model_records(media_type=media_type)
    required = set(required_adapter_abilities or [])

    if verified_only:
        records = [
            record
            for record in records
            if record.get("api_contract_verified", True)
        ]

    if required:
        records = [
            record
            for record in records
            if required.intersection(model_ability_tags(record))
        ]

    return records


def parse_api_model(model: str, media_type: str) -> tuple[str, str]:
    if model and model.startswith("api/"):
        _, provider, model_id = model.split("/", 2)
        return provider, model_id

    metadata = MODEL_CONFIG.get("models", {}).get(model)
    if metadata and _resolve_media_type(metadata.get("type") or []) == media_type:
        return metadata.get("provider", ""), model

    return "", model


def media_capabilities(provider: str, model: str, media_type: str) -> dict[str, Any]:
    metadata = MODEL_CONFIG.get("models", {}).get(model, {})
    capabilities = metadata.get("capabilities")
    if capabilities:
        return deepcopy(capabilities)

    if media_type == "image":
        return {
            "ability_type": "image_generation",
            "ability_types": ["text_to_image"],
            "adapter_ability_types": ["text_to_image"],
            "input_modalities": ["text"],
            "adapter_input_modalities": ["text"],
            "api_contract_verified": False,
        }

    return {
        "ability_type": "image_to_video",
        "ability_types": [],
        "adapter_ability_types": ["first_frame_i2v"],
        "input_modalities": ["text", "image"],
        "adapter_input_modalities": ["text", "image"],
        "api_contract_verified": False,
        "duration": {"min": 3, "max": 15, "integer": True, "verified": False},
    }


def video_capabilities(provider: str, model: str) -> dict[str, Any]:
    return media_capabilities(provider, model, "video")


def image_capabilities(provider: str, model: str) -> dict[str, Any]:
    return media_capabilities(provider, model, "image")


def model_ability_tags(record: dict[str, Any]) -> set[str]:
    tags = set(record.get("adapter_ability_types") or [])
    tags.update(record.get("ability_types") or [])

    if record.get("ability_type"):
        tags.add(record["ability_type"])

    tags.update(record.get("type") or [])
    return tags


def _workflow_info(model_id: str, metadata: dict[str, Any], media_type: str) -> dict[str, Any]:
    provider = metadata.get("provider", "")
    capabilities = media_capabilities(provider, model_id, media_type)

    return {
        "key": f"api/{provider}/{model_id}",
        "name": model_id,
        "display_name": f"{metadata.get('name') or model_id} - API {provider.title()}",
        "source": "api",
        "provider": provider,
        "model": model_id,
        "media_type": media_type,
        "type": metadata.get("type", []),
        "capabilities": capabilities,
        "ability_type": capabilities.get("ability_type"),
        "ability_types": capabilities.get("ability_types", []),
        "adapter_ability_types": capabilities.get("adapter_ability_types", []),
        "input_modalities": capabilities.get("input_modalities", []),
        "adapter_input_modalities": capabilities.get("adapter_input_modalities", []),
        "api_contract_verified": capabilities.get("api_contract_verified", False),
        "concurrency": metadata.get("concurrency"),
    }


def _resolve_media_type(types: list[str]) -> str:
    if "video" in types:
        return "video"
    if any(item in types for item in ("t2i", "i2i", "image")):
        return "image"
    return ""
