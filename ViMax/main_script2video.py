import asyncio
import yaml

from pipelines.script2video_pipeline import Script2VideoPipeline
from tools.render_backend import RenderBackend
from utils.gemini_client_chat_model import GeminiClientChatModel


# SET YOUR OWN SCRIPT, USER REQUIREMENT, AND STYLE HERE
script = \
"""
    黄昏时分，旧火车站外下起了小雨。林夏抱着一个纸袋站在屋檐下，忽然在人群中认出了多年未见的周远，向她走来。

"真的是你？"周远停下脚步，眼中满是惊讶。

"我以为你再也不会回这座城市了，"林夏淡淡地笑道。

两人并肩走进车站的小店，暖黄色的灯光映在玻璃窗上。周远买了两杯热茶，轻声说道："当年我走得仓促，没来得及道别。这件事我一直想跟你道歉。"

林夏捧着茶杯，沉默了片刻。"那时候我确实生气，但后来想通了。人总是要去自己该去的地方。"

这时，站内广播响起，说列车即将进站。周远望着她，说："这次回来，是想问你——你愿不愿意跟我去看一次海。"

林夏愣了一下，窗外的雨丝在风中斜斜飘落。她轻声问："如果我答应，你会不会又悄悄离开？"

周远摇了摇头。"不会了，再也不会了。"

站台上，列车的灯光从远处越来越近。林夏把纸袋递给他，笑着说："里面是你最喜欢的桂花糕。车来了，咱们边走边说吧。"

周远接过纸袋，也笑了。雨夜的风掠过站台，像是把多年前那些未曾说出口的话，轻轻地带到了此刻。
"""

# 用户需求：视频的镜头数量不受限制，视频风格为动画风格，内容要与脚本一致。而且必须是吉卜力风格的动画
style = "High-quality 2D anime feature film style, Ghibli-style character design, warm color palette, detailed backgrounds, expressive character animation, cinematic composition, and storytelling that captures the emotional depth of the script. Must be Ghibli-style, no photorealism, no live-action look, no realistic skin texture. Use anime-style faces, anime-style eyes, clean cel-shading, stylized line art, and consistent animated-film character design across all shots."

user_requirement = """
There is no limtation on the number of shots in the video. The content must be consistent with the script, faithfully depicting the story, characters, and emotions conveyed in the script. Each scene should be carefully crafted to capture the essence of the narrative, with attention to detail in character expressions, backgrounds, and overall atmosphere.
The entire film must remain in a consistent 2D anime movie style.
No photorealism, no live-action look, no realistic skin texture.
Use anime-style faces, anime-style eyes, clean cel-shading, stylized line art,
and consistent animated-film character design across all shots.
"""


async def main():
    config_path = "configs/script2video.yaml"

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    chat_model = GeminiClientChatModel(**config["chat_model"]["init_args"])
    backend = RenderBackend.from_config(config)

    pipeline = Script2VideoPipeline(
        chat_model=chat_model,
        image_generator=backend.image_generator,
        video_generator=backend.video_generator,
        working_dir=config["working_dir"],
    )

    await pipeline(
        script=script,
        user_requirement=user_requirement,
        style=style,
    )


if __name__ == "__main__":
    asyncio.run(main())