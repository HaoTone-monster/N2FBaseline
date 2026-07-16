# open ai key 
export GEMINI_API_KEY="YOUR_API_KEY"

# open ai key (aliyun, deepseek r1)
# export OPENAI_API_KEY=

# LLM: gpt4-o | deepseek-r1 | deepseek-v3 | qwen2.5-72b-instruct | llama3.3-70b-instruct
# gen_model: ROICtrl | StoryDiffusion
# Image2Video: SVD | I2Vgen | CogVideoX | Wan2.1 | HunyuanVideo_I2V
# CUDA_VISIBLE_DEVICES=0,1 python3 run_movieagent_gemini.py \
#     --script_path /home/dancer/pro/novel2film/MovieAgent-main/data/timestamp/script_synopsis.json \
#     --character_photo_path /home/dancer/pro/novel2film/MovieAgent-main/data/timestamp/character_list \
#     --LLM gemini-3.1-pro-preview \
#     --gen_model NanoBanana \
#     --audio_model VALL-E \
#     --talk_model Hallo2\
#     --Image2Video LTX23

export DASHSCOPE_API_KEY="YOUR_API_KEY"

CUDA_VISIBLE_DEVICES=0 python3 run_movieagent_gemini.py \
    --script_path /home/dancer/pro/novel2film/MovieAgent-main/data/station/script_synopsis.json \
    --character_photo_path /home/dancer/pro/novel2film/MovieAgent-main/data/station/character_list \
    --LLM gemini-3.1-pro-preview \
    --gen_model NanoBanana \
    --audio_model VALL-E \
    --talk_model Hallo2 \
    --Image2Video WAN27