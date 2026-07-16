# Add these entries to backend/models/config_model.py if the WebUI model selector
# refuses to display your new models.
#
# Because Video-Claw has changed this registry several times, the safest method is:
# 1) find existing entries for gemini-2.5-flash, wan2.7-image, wan2.7-i2v
# 2) copy those entries
# 3) only change model/name/id/capability as below.
#
# Required logical entries:
# - gemini3.1flashpreview: provider=gemini, types/capabilities include llm, vlm, eval/text
# - gemini3.1imagepreview: provider=gemini, types/capabilities include image_t2i and image_it2i
# - wan2.7-r2v: provider=dashscope, types/capabilities include video/i2v/r2v

# PSEUDO PATCH EXAMPLE, adapt field names to your local config_model.py:
NEW_MODELS = [
    {
        "id": "gemini3.1flashpreview",
        "name": "gemini3.1flashpreview",
        "provider": "gemini",
        "type": "llm",
        "capabilities": ["llm", "vlm", "eval", "text", "vision"],
        "enabled": True,
    },
    {
        "id": "gemini3.1imagepreview",
        "name": "gemini3.1imagepreview",
        "provider": "gemini",
        "type": "image",
        "capabilities": ["image_t2i", "image_it2i", "text-to-image", "image-to-image"],
        "enabled": True,
    },
    {
        "id": "wan2.7-r2v",
        "name": "wan2.7-r2v",
        "provider": "dashscope",
        "type": "video",
        "capabilities": ["video", "i2v", "r2v", "image-to-video"],
        "enabled": True,
    },
]
