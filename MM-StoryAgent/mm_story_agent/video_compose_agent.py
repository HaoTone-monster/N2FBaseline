from pathlib import Path
from typing import List, Union, Dict
import random
import re
from datetime import timedelta

from tqdm import trange
import numpy as np
import librosa
import cv2
from zhon.hanzi import punctuation as zh_punc
from moviepy.editor import ImageClip, AudioFileClip, CompositeAudioClip, \
    CompositeVideoClip, ColorClip, VideoFileClip, VideoClip, TextClip, concatenate_audioclips 
import moviepy.video.compositing.transitions as transfx
from moviepy.audio.AudioClip import AudioArrayClip
from moviepy.audio.fx.all import audio_loop
from moviepy.video.tools.subtitles import SubtitlesClip

from mm_story_agent.base import register_tool


def generate_srt(timestamps: List,
                 captions: List,
                 save_path: Union[str, Path],
                 max_single_length: int = 30):
    
    def format_time(seconds: float) -> str:
        td = timedelta(seconds=seconds)
        total_seconds = int(td.total_seconds())
        millis = int((td.total_seconds() - total_seconds) * 1000)
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02}:{minutes:02}:{seconds:02},{millis:03}"
    
    srt_content = []
    num_caps = len(timestamps)

    for idx in range(num_caps):
        start_time, end_time = timestamps[idx]
        caption_chunks = split_caption(captions[idx], max_single_length).split("\n")
        num_chunks = len(caption_chunks)
        
        if num_chunks == 0:
            continue

        segment_duration = (end_time - start_time) / num_chunks

        for chunk_idx, chunk in enumerate(caption_chunks):
            chunk_start_time = start_time + segment_duration * chunk_idx
            chunk_end_time = start_time + segment_duration * (chunk_idx + 1)
            start_time_str = format_time(chunk_start_time)
            end_time_str = format_time(chunk_end_time)
            srt_content.append(f"{len(srt_content) + 1}\n{start_time_str} --> {end_time_str}\n{chunk}\n\n")

    with open(save_path, 'w') as srt_file:
        srt_file.writelines(srt_content)

def add_caption(captions,
                srt_path,
                timestamps,
                video_clip,
                max_single_length: int = 30,
                caption_area_height: int = 120,
                bottom_padding: int = 10,
                **caption_config):
    """
    给视频加字幕，并把字幕放在底部新增黑带区域中，而不是贴到整个视频最底边。
    """
    if not isinstance(srt_path, Path):
        srt_path = Path(srt_path)

    generate_srt(timestamps, captions, srt_path, max_single_length)

    generator = lambda txt: TextClip(txt, **caption_config)
    subtitles = SubtitlesClip(str(srt_path), generator)

    video_w, video_h = video_clip.size

    # 字幕区顶部位置 = 总高度 - 黑带高度
    caption_top_y = video_h - caption_area_height

    # 把字幕放在黑带区域里，留一点上下边距
    def subtitle_position(get_frame, t):
        sub = subtitles
        try:
            h = sub.h
        except Exception:
            h = 40

        # 放在黑带中间略微偏上一点
        y = caption_top_y + max((caption_area_height - h) // 2 - bottom_padding, 0)
        return ("center", y)

    captioned_clip = CompositeVideoClip([
        video_clip,
        subtitles.set_position(lambda t: subtitle_position(None, t))
    ], size=video_clip.size).set_duration(video_clip.duration)

    if video_clip.audio is not None:
        captioned_clip = captioned_clip.set_audio(video_clip.audio)

    return captioned_clip

# def add_caption(captions: List,
#                 srt_path: Union[str, Path],
#                 timestamps: List,
#                 video_clip: VideoClip,
#                 max_single_length: int = 30,
#                 **caption_config):
#     generate_srt(timestamps, captions, srt_path, max_single_length)

#     generator = lambda txt: TextClip(txt, **caption_config)
#     subtitles = SubtitlesClip(srt_path.__str__(), generator)
#     captioned_clip = CompositeVideoClip([video_clip,
#                                          subtitles.set_position(("center", "bottom"), relative=True)])
#     return captioned_clip


def split_keep_separator(text, separator):
    pattern = f'([{re.escape(separator)}])'
    pieces = re.split(pattern, text)
    return pieces


def split_caption(caption, max_length=30):
    lines = []
    if ord(caption[0]) >= ord("a") and ord(caption[0]) <= ord("z") or ord(caption[0]) >= ord("A") and ord(caption[0]) <= ord("Z"):
        words = caption.split(" ")
        current_words = []
        for word in words:
            if len(" ".join(current_words + [word])) <= max_length:
                current_words += [word]
            else:
                if current_words:
                    lines.append(" ".join(current_words))
                    current_words = []

        if current_words:
            lines.append(" ".join(current_words))
    else:
        sentences = split_keep_separator(caption, zh_punc)
        current_line = ""
        for sentence in sentences:
            if len(current_line + sentence) <= max_length:
                current_line += sentence
            else:
                if current_line:
                    lines.append(current_line)
                    current_line = ""
                if sentence.startswith(tuple(zh_punc)):
                    if lines:
                        lines[-1] += sentence[0]
                    current_line = sentence[1:]
                else:
                    current_line = sentence

        if current_line:
            lines.append(current_line.strip())

    return '\n'.join(lines)

from moviepy.editor import CompositeVideoClip, ColorClip

def add_bottom_black_area(clip, black_area_height: int = 64):
    """
    在视频底部新增一块黑色区域用于字幕，不遮挡原图内容。
    """
    original_w, original_h = clip.size
    new_h = original_h + black_area_height

    # 新建更高的黑色背景画布
    bg = ColorClip(
        size=(original_w, new_h),
        color=(0, 0, 0),
        duration=clip.duration
    )

    # 原视频放在顶部
    clip = clip.set_position((0, 0))

    extended_clip = CompositeVideoClip(
        [bg, clip],
        size=(original_w, new_h)
    ).set_duration(clip.duration)

    if clip.audio is not None:
        extended_clip = extended_clip.set_audio(clip.audio)

    return extended_clip

# def add_bottom_black_area(clip: VideoFileClip,
#                           black_area_height: int = 64):
#     """
#     Add a black area at the bottom of the video clip (for captions).

#     Args:
#         clip (VideoFileClip): Video clip to be processed.
#         black_area_height (int): Height of the black area.

#     Returns:
#         VideoFileClip: Processed video clip.
#     """
#     black_bar = ColorClip(size=(clip.w, black_area_height), color=(0, 0, 0), duration=clip.duration)
#     extended_clip = CompositeVideoClip([clip, black_bar.set_position(("center", "bottom"))])
#     return extended_clip


def add_zoom_effect(clip, speed=1.0, mode='in', position='center'):
    fps = clip.fps
    duration = clip.duration
    total_frames = int(duration * fps)
    def main(getframe, t):
        frame = getframe(t)
        h, w = frame.shape[: 2]
        i = t * fps
        if mode == 'out':
            i = total_frames - i
        zoom = 1 + (i * ((0.1 * speed) / total_frames))
        positions = {'center':  [(w - (w * zoom)) / 2,  (h - (h  *  zoom)) / 2],
                     'left': [0, (h - (h * zoom)) / 2],
                     'right': [(w - (w * zoom)), (h - (h * zoom)) / 2],
                     'top': [(w - (w * zoom)) / 2, 0],
                     'topleft': [0, 0],
                     'topright': [(w - (w * zoom)), 0],
                     'bottom': [(w - (w * zoom)) / 2, (h - (h * zoom))],
                     'bottomleft': [0, (h - (h * zoom))],
                     'bottomright': [(w - (w * zoom)), (h - (h * zoom))]}
        tx, ty = positions[position]
        M = np.array([[zoom, 0, tx], [0, zoom, ty]])
        frame = cv2.warpAffine(frame, M, (w, h))
        return frame
    return clip.fl(main)


def add_move_effect(clip, direction="left", move_raito=0.95):

    orig_width = clip.size[0]
    orig_height = clip.size[1]

    new_width = int(orig_width / move_raito)
    new_height = int(orig_height / move_raito)
    clip = clip.resize(width=new_width, height=new_height)

    if direction == "left":
        start_position = (0, 0)
        end_position = (orig_width - new_width, 0) 
    elif direction == "right":
        start_position = (orig_width - new_width, 0)
        end_position = (0, 0)

    duration = clip.duration
    moving_clip = clip.set_position(
        lambda t: (start_position[0] + (
            end_position[0] - start_position[0]) / duration * t, start_position[1])
    )

    final_clip = CompositeVideoClip([moving_clip], size=(orig_width, orig_height))

    return final_clip


def add_slide_effect(clips, slide_duration):
    ####### CAUTION: requires at least `slide_duration` of silence at the end of each clip #######
    durations = [clip.duration for clip in clips]
    first_clip = CompositeVideoClip(
        [clips[0].fx(transfx.slide_out, duration=slide_duration, side="left")]
    ).set_start(0)

    slide_out_sides = ["left"]
    videos = [first_clip]

    out_to_in_mapping = {"left": "right", "right": "left"}
    
    for idx, clip in enumerate(clips[1: -1], start=1):
        # For all other clips in the middle, we need them to slide in to the previous clip and out for the next one

        # determine `slide_in_side` according to the `slide_out_side` of the previous clip
        slide_in_side = out_to_in_mapping[slide_out_sides[-1]]
        
        slide_out_side = "left" if random.random() <= 0.5 else "right"
        slide_out_sides.append(slide_out_side)
                
        videos.append(
            (
                CompositeVideoClip(
                    [clip.fx(transfx.slide_in, duration=slide_duration, side=slide_in_side)]
                )
                .set_start(sum(durations[:idx]) - (slide_duration) * idx)
                .fx(transfx.slide_out, duration=slide_duration, side=slide_out_side)
            )
        )
    
    last_clip = CompositeVideoClip(
        [clips[-1].fx(transfx.slide_in, duration=slide_duration, side=out_to_in_mapping[slide_out_sides[-1]])]
    ).set_start(sum(durations[:-1]) - slide_duration * (len(clips) - 1))
    videos.append(last_clip)

    video = CompositeVideoClip(videos)
    return video

def compose_video(
    story_dir,
    save_path,
    captions,
    music_path,
    num_pages,
    fps=10,
    audio_sample_rate=16000,
    audio_codec="mp3",
    caption_config={},
    fade_duration=1.0,
    slide_duration=0.4,
    zoom_speed=0.5,
    move_ratio=0.95,
    sound_volume=0.2,
    music_volume=0.2,
    bg_speech_ratio=0.4,
    default_page_duration=4.0,
    chars_per_second=4.5,
    min_page_duration=3.0,
    max_page_duration=12.0,
):
    if not isinstance(story_dir, Path):
        story_dir = Path(story_dir)
    if not isinstance(save_path, Path):
        save_path = Path(save_path)
    if music_path is not None and not isinstance(music_path, Path):
        music_path = Path(music_path)

    sound_dir = story_dir / "sound"
    image_dir = story_dir / "image"
    speech_dir = story_dir / "speech"

    video_clips = []
    cur_duration = 0
    timestamps = []

    def make_silence(duration_sec):
        duration_sec = max(float(duration_sec), 0.01)
        return AudioArrayClip(
            np.zeros((int(audio_sample_rate * duration_sec), 2)),
            fps=audio_sample_rate
        )

    def safe_rms_from_file(audio_file):
        if audio_file is None:
            return 0.05
        try:
            audio_array, _ = librosa.core.load(str(audio_file), sr=None)
            rms = librosa.feature.rms(y=audio_array)[0].mean()
            return max(float(rms), 1e-6)
        except Exception:
            return 0.05

    def estimate_page_duration(page_text: str):
        """
        根据文本长度自适应估算页面时长。
        逻辑：
        1. 去掉空白字符
        2. 按 chars_per_second 估算阅读时间
        3. 用 default_page_duration 作为基础下限
        4. 再整体夹到 [min_page_duration, max_page_duration]
        """
        if page_text is None:
            page_text = ""
        text = "".join(str(page_text).split())
        text_len = len(text)

        # 估算阅读时长
        if chars_per_second <= 0:
            chars_per_second_local = 4.5
        else:
            chars_per_second_local = chars_per_second

        estimated = text_len / chars_per_second_local
        estimated = max(default_page_duration, estimated)
        estimated = max(min_page_duration, estimated)
        estimated = min(max_page_duration, estimated)
        return estimated

    for page in trange(1, num_pages + 1):
        slide_silence = make_silence(slide_duration)
        fade_silence = make_silence(fade_duration)

        speech_file = None
        single_utterance = True

        # --------------------------------------------------
        # 1. speech 轨：有就用；没有就按文本长度自适应静音轨
        # --------------------------------------------------
        if (speech_dir / f"p{page}.wav").exists():
            speech_file = speech_dir / f"p{page}.wav"
            speech_clip = AudioFileClip(str(speech_file), fps=audio_sample_rate)
            speech_clip = concatenate_audioclips([fade_silence, speech_clip, fade_silence])

            if page == 1:
                speech_clip = concatenate_audioclips([speech_clip, slide_silence])
                timestamps.append([
                    cur_duration + fade_duration,
                    cur_duration + speech_clip.duration - fade_duration - slide_duration
                ])
                cur_duration += speech_clip.duration - slide_duration
            else:
                speech_clip = concatenate_audioclips([slide_silence, speech_clip, slide_silence])
                timestamps.append([
                    cur_duration + fade_duration + slide_duration,
                    cur_duration + speech_clip.duration - fade_duration - slide_duration
                ])
                cur_duration += speech_clip.duration - slide_duration

        else:
            speech_files = list(speech_dir.glob(f"p{page}_*.wav"))
            speech_files = sorted(
                speech_files,
                key=lambda x: int(x.stem.split("_")[-1])
            ) if speech_files else []

            if len(speech_files) > 0:
                single_utterance = False
                speech_clips = []

                for utt_idx, cur_speech_file in enumerate(speech_files):
                    cur_clip = AudioFileClip(str(cur_speech_file), fps=audio_sample_rate)

                    if utt_idx == 0:
                        timestamps.append([
                            cur_duration + fade_duration,
                            cur_duration + fade_duration + cur_clip.duration
                        ])
                        cur_duration += cur_clip.duration + fade_duration
                    elif utt_idx == len(speech_files) - 1:
                        timestamps.append([
                            cur_duration,
                            cur_duration + cur_clip.duration
                        ])
                        cur_duration += cur_clip.duration + fade_duration + slide_duration
                    else:
                        timestamps.append([
                            cur_duration,
                            cur_duration + cur_clip.duration
                        ])
                        cur_duration += cur_clip.duration

                    speech_clips.append(cur_clip)

                speech_clip = concatenate_audioclips([fade_silence] + speech_clips + [fade_silence])
                speech_file = speech_files[0]

                if page == 1:
                    speech_clip = concatenate_audioclips([speech_clip, slide_silence])
                else:
                    speech_clip = concatenate_audioclips([slide_silence, speech_clip, slide_silence])

            else:
                # -------- 无 speech 文件：按文本长度自适应页面时长 --------
                single_utterance = True

                page_text = captions[page - 1] if page - 1 < len(captions) else ""
                adaptive_duration = estimate_page_duration(page_text)

                if page == 1:
                    speech_clip = concatenate_audioclips([
                        fade_silence,
                        make_silence(adaptive_duration),
                        fade_silence,
                        slide_silence
                    ])
                    timestamps.append([
                        cur_duration + fade_duration,
                        cur_duration + speech_clip.duration - fade_duration - slide_duration
                    ])
                    cur_duration += speech_clip.duration - slide_duration
                else:
                    speech_clip = concatenate_audioclips([
                        slide_silence,
                        fade_silence,
                        make_silence(adaptive_duration),
                        fade_silence,
                        slide_silence
                    ])
                    timestamps.append([
                        cur_duration + fade_duration + slide_duration,
                        cur_duration + speech_clip.duration - fade_duration - slide_duration
                    ])
                    cur_duration += speech_clip.duration - slide_duration

        speech_rms = safe_rms_from_file(speech_file)

        # --------------------------------------------------
        # 2. image 轨
        # --------------------------------------------------
        image_file = image_dir / f"p{page}.png"
        if not image_file.exists():
            raise FileNotFoundError(f"Image file not found: {image_file}")

        image_clip = ImageClip(str(image_file))
        image_clip = image_clip.set_duration(speech_clip.duration).set_fps(fps)
        image_clip = image_clip.crossfadein(fade_duration).crossfadeout(fade_duration)

        if random.random() <= 0.5:
            zoom_mode = "in" if random.random() <= 0.5 else "out"
            image_clip = add_zoom_effect(image_clip, zoom_speed, zoom_mode)
        else:
            direction = "left" if random.random() <= 0.5 else "right"
            image_clip = add_move_effect(image_clip, direction=direction, move_raito=move_ratio)

        # --------------------------------------------------
        # 3. sound 轨：有就混，没有就只保留 speech/silence
        # --------------------------------------------------
        sound_file = sound_dir / f"p{page}.wav"
        if sound_file.exists():
            sound_clip = AudioFileClip(str(sound_file), fps=audio_sample_rate)
            sound_clip = sound_clip.audio_fadein(fade_duration)

            if sound_clip.duration < speech_clip.duration:
                sound_clip = audio_loop(sound_clip, duration=speech_clip.duration)
            else:
                sound_clip = sound_clip.subclip(0, speech_clip.duration)

            sound_rms = safe_rms_from_file(sound_file)
            ratio = speech_rms / max(sound_rms, 1e-6) * bg_speech_ratio
            audio_clip = CompositeAudioClip([
                speech_clip,
                sound_clip.volumex(sound_volume * ratio).audio_fadeout(fade_duration)
            ])
        else:
            audio_clip = speech_clip

        video_clip = image_clip.set_audio(audio_clip)
        video_clips.append(video_clip)

    # --------------------------------------------------
    # 4. 拼接视频 + 字幕
    # --------------------------------------------------
    composite_clip = add_slide_effect(video_clips, slide_duration=slide_duration)

    caption_config = caption_config.copy()
    if "font" in caption_config:
        font_path = Path(caption_config["font"])
        if not font_path.is_absolute():
            font_path = Path.cwd() / font_path
        if not font_path.exists():
            raise FileNotFoundError(f"Caption font not found: {font_path}")
        caption_config["font"] = str(font_path)
    black_area_height = caption_config["area_height"]
    max_caption_length = caption_config["max_length"]
    del caption_config["area_height"]
    del caption_config["max_length"]

    composite_clip = add_bottom_black_area(
        composite_clip,
        black_area_height=black_area_height
    )

    composite_clip = add_caption(
        captions=captions,
        srt_path=story_dir / "captions.srt",
        timestamps=timestamps,
        video_clip=composite_clip,
        max_single_length=max_caption_length,
        caption_area_height=black_area_height,
        bottom_padding=10,
        **caption_config
    )

    # --------------------------------------------------
    # 5. music 轨：有就混，没有就跳过
    # --------------------------------------------------
    if music_path is not None and Path(music_path).exists():
        music_clip = AudioFileClip(str(music_path), fps=audio_sample_rate)
        music_rms = safe_rms_from_file(music_path)
        ratio = speech_rms / max(music_rms, 1e-6) * bg_speech_ratio

        if music_clip.duration < composite_clip.duration:
            music_clip = audio_loop(music_clip, duration=composite_clip.duration)
        else:
            music_clip = music_clip.subclip(0, composite_clip.duration)

        all_audio_clip = CompositeAudioClip([
            composite_clip.audio,
            music_clip.volumex(music_volume * ratio)
        ])
        composite_clip = composite_clip.set_audio(all_audio_clip)

    composite_clip.write_videofile(
        str(save_path),
        audio_fps=audio_sample_rate,
        audio_codec=audio_codec,
    )

# def compose_video(
#     story_dir,
#     save_path,
#     captions,
#     music_path,
#     num_pages,
#     fps=10,
#     audio_sample_rate=16000,
#     audio_codec="mp3",
#     caption_config={},
#     fade_duration=1.0,
#     slide_duration=0.4,
#     zoom_speed=0.5,
#     move_ratio=0.95,
#     sound_volume=0.2,
#     music_volume=0.2,
#     bg_speech_ratio=0.4,
#     default_page_duration=10.0,
# ):
#     if not isinstance(story_dir, Path):
#         story_dir = Path(story_dir)
#     if not isinstance(save_path, Path):
#         save_path = Path(save_path)
#     if music_path is not None and not isinstance(music_path, Path):
#         music_path = Path(music_path)

#     sound_dir = story_dir / "sound"
#     image_dir = story_dir / "image"
#     speech_dir = story_dir / "speech"

#     video_clips = []
#     cur_duration = 0
#     timestamps = []

#     def make_silence(duration_sec):
#         duration_sec = max(float(duration_sec), 0.01)
#         return AudioArrayClip(
#             np.zeros((int(audio_sample_rate * duration_sec), 2)),
#             fps=audio_sample_rate
#         )

#     def safe_rms_from_file(audio_file):
#         if audio_file is None:
#             return 0.05
#         try:
#             audio_array, _ = librosa.core.load(str(audio_file), sr=None)
#             rms = librosa.feature.rms(y=audio_array)[0].mean()
#             return max(float(rms), 1e-6)
#         except Exception:
#             return 0.05

#     for page in trange(1, num_pages + 1):
#         slide_silence = make_silence(slide_duration)
#         fade_silence = make_silence(fade_duration)

#         speech_file = None
#         single_utterance = True

#         # --------------------------------------------------
#         # 1. speech 轨：有就用；没有就用固定时长静音轨
#         # --------------------------------------------------
#         if (speech_dir / f"p{page}.wav").exists():
#             speech_file = speech_dir / f"p{page}.wav"
#             speech_clip = AudioFileClip(str(speech_file), fps=audio_sample_rate)
#             speech_clip = concatenate_audioclips([fade_silence, speech_clip, fade_silence])

#             if page == 1:
#                 speech_clip = concatenate_audioclips([speech_clip, slide_silence])
#                 timestamps.append([
#                     cur_duration + fade_duration,
#                     cur_duration + speech_clip.duration - fade_duration - slide_duration
#                 ])
#                 cur_duration += speech_clip.duration - slide_duration
#             else:
#                 speech_clip = concatenate_audioclips([slide_silence, speech_clip, slide_silence])
#                 timestamps.append([
#                     cur_duration + fade_duration + slide_duration,
#                     cur_duration + speech_clip.duration - fade_duration - slide_duration
#                 ])
#                 cur_duration += speech_clip.duration - slide_duration

#         else:
#             speech_files = list(speech_dir.glob(f"p{page}_*.wav"))
#             speech_files = sorted(speech_files, key=lambda x: int(x.stem.split("_")[-1])) if speech_files else []

#             if len(speech_files) > 0:
#                 single_utterance = False
#                 speech_clips = []

#                 for utt_idx, cur_speech_file in enumerate(speech_files):
#                     cur_clip = AudioFileClip(str(cur_speech_file), fps=audio_sample_rate)

#                     if utt_idx == 0:
#                         timestamps.append([
#                             cur_duration + fade_duration,
#                             cur_duration + fade_duration + cur_clip.duration
#                         ])
#                         cur_duration += cur_clip.duration + fade_duration
#                     elif utt_idx == len(speech_files) - 1:
#                         timestamps.append([
#                             cur_duration,
#                             cur_duration + cur_clip.duration
#                         ])
#                         cur_duration += cur_clip.duration + fade_duration + slide_duration
#                     else:
#                         timestamps.append([
#                             cur_duration,
#                             cur_duration + cur_clip.duration
#                         ])
#                         cur_duration += cur_clip.duration

#                     speech_clips.append(cur_clip)

#                 speech_clip = concatenate_audioclips([fade_silence] + speech_clips + [fade_silence])
#                 speech_file = speech_files[0]

#                 if page == 1:
#                     speech_clip = concatenate_audioclips([speech_clip, slide_silence])
#                 else:
#                     speech_clip = concatenate_audioclips([slide_silence, speech_clip, slide_silence])

#             else:
#                 # -------- 无 speech 文件：改用固定页时长静音轨 --------
#                 single_utterance = True

#                 if page == 1:
#                     speech_clip = concatenate_audioclips([
#                         fade_silence,
#                         make_silence(default_page_duration),
#                         fade_silence,
#                         slide_silence
#                     ])
#                     timestamps.append([
#                         cur_duration + fade_duration,
#                         cur_duration + speech_clip.duration - fade_duration - slide_duration
#                     ])
#                     cur_duration += speech_clip.duration - slide_duration
#                 else:
#                     speech_clip = concatenate_audioclips([
#                         slide_silence,
#                         fade_silence,
#                         make_silence(default_page_duration),
#                         fade_silence,
#                         slide_silence
#                     ])
#                     timestamps.append([
#                         cur_duration + fade_duration + slide_duration,
#                         cur_duration + speech_clip.duration - fade_duration - slide_duration
#                     ])
#                     cur_duration += speech_clip.duration - slide_duration

#         # 多段 speech 情况下，前面已经单独加过 timestamps
#         if single_utterance is False:
#             pass

#         speech_rms = safe_rms_from_file(speech_file)

#         # --------------------------------------------------
#         # 2. image 轨
#         # --------------------------------------------------
#         image_file = image_dir / f"p{page}.png"
#         if not image_file.exists():
#             raise FileNotFoundError(f"Image file not found: {image_file}")

#         image_clip = ImageClip(str(image_file))
#         image_clip = image_clip.set_duration(speech_clip.duration).set_fps(fps)
#         image_clip = image_clip.crossfadein(fade_duration).crossfadeout(fade_duration)

#         if random.random() <= 0.5:
#             zoom_mode = "in" if random.random() <= 0.5 else "out"
#             image_clip = add_zoom_effect(image_clip, zoom_speed, zoom_mode)
#         else:
#             direction = "left" if random.random() <= 0.5 else "right"
#             image_clip = add_move_effect(image_clip, direction=direction, move_raito=move_ratio)

#         # --------------------------------------------------
#         # 3. sound 轨：有就混，没有就只保留 speech/silence
#         # --------------------------------------------------
#         sound_file = sound_dir / f"p{page}.wav"
#         if sound_file.exists():
#             sound_clip = AudioFileClip(str(sound_file), fps=audio_sample_rate)
#             sound_clip = sound_clip.audio_fadein(fade_duration)

#             if sound_clip.duration < speech_clip.duration:
#                 sound_clip = audio_loop(sound_clip, duration=speech_clip.duration)
#             else:
#                 sound_clip = sound_clip.subclip(0, speech_clip.duration)

#             sound_rms = safe_rms_from_file(sound_file)
#             ratio = speech_rms / max(sound_rms, 1e-6) * bg_speech_ratio
#             audio_clip = CompositeAudioClip([
#                 speech_clip,
#                 sound_clip.volumex(sound_volume * ratio).audio_fadeout(fade_duration)
#             ])
#         else:
#             audio_clip = speech_clip

#         video_clip = image_clip.set_audio(audio_clip)
#         video_clips.append(video_clip)

#     # --------------------------------------------------
#     # 4. 拼接视频 + 字幕
#     # --------------------------------------------------
#     composite_clip = add_slide_effect(video_clips, slide_duration=slide_duration)

#     caption_config = caption_config.copy()
#     black_area_height = caption_config["area_height"]
#     max_caption_length = caption_config["max_length"]
#     del caption_config["area_height"]
#     del caption_config["max_length"]

#     composite_clip = add_bottom_black_area(
#         composite_clip,
#         black_area_height=black_area_height
#     )

#     composite_clip = add_caption(
#         captions,
#         story_dir / "captions.srt",
#         timestamps,
#         composite_clip,
#         max_caption_length,
#         **caption_config
#     )

#     # --------------------------------------------------
#     # 5. music 轨：有就混，没有就跳过
#     # --------------------------------------------------
#     if music_path is not None and Path(music_path).exists():
#         music_clip = AudioFileClip(str(music_path), fps=audio_sample_rate)
#         music_rms = safe_rms_from_file(music_path)
#         ratio = speech_rms / max(music_rms, 1e-6) * bg_speech_ratio

#         if music_clip.duration < composite_clip.duration:
#             music_clip = audio_loop(music_clip, duration=composite_clip.duration)
#         else:
#             music_clip = music_clip.subclip(0, composite_clip.duration)

#         all_audio_clip = CompositeAudioClip([
#             composite_clip.audio,
#             music_clip.volumex(music_volume * ratio)
#         ])
#         composite_clip = composite_clip.set_audio(all_audio_clip)

#     composite_clip.write_videofile(
#         str(save_path),
#         audio_fps=audio_sample_rate,
#         audio_codec=audio_codec,
#     )


@register_tool("slideshow_video_compose")
class SlideshowVideoComposeAgent:

    def __init__(self, cfg) -> None:
        self.cfg = cfg

    def adjust_caption_config(self, width, height):
        area_height = int(height * 0.06)
        fontsize = int((width + height) / 2 * 0.025)
        return {
            "fontsize": fontsize,
            "area_height": area_height
        }

    def call(self, params: Dict):
        story_dir = Path(params["story_dir"])
        pages = params["pages"]

        save_path = story_dir / "output.mp4"

        music_path = story_dir / "music" / "music.wav"
        if not music_path.exists():
            music_path = None

        compose_video(
            story_dir=story_dir,
            save_path=save_path,
            captions=pages,
            music_path=music_path,
            num_pages=len(pages),
            fps=params.get("fps", 8),
            audio_sample_rate=params.get("audio_sample_rate", 16000),
            audio_codec=params.get("audio_codec", "mp3"),
            caption_config=params.get("caption", {}),
            fade_duration=params.get("slideshow_effect", {}).get("fade_duration", 1.0),
            slide_duration=params.get("slideshow_effect", {}).get("slide_duration", 0.4),
            zoom_speed=params.get("slideshow_effect", {}).get("zoom_speed", 0.5),
            move_ratio=params.get("slideshow_effect", {}).get("move_ratio", 0.95),
            sound_volume=params.get("slideshow_effect", {}).get("sound_volume", 0.2),
            music_volume=params.get("slideshow_effect", {}).get("music_volume", 0.2),
            bg_speech_ratio=params.get("slideshow_effect", {}).get("bg_speech_ratio", 0.4),
            default_page_duration=params.get("default_page_duration", 4.0),
            chars_per_second=params.get("chars_per_second", 4.5),
            min_page_duration=params.get("min_page_duration", 3.0),
            max_page_duration=params.get("max_page_duration", 12.0),
        )

        return {
            "modality": "video"
        }