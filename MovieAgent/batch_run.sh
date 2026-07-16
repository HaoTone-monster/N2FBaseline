export GEMINI_API_KEY="YOUR_API_KEY"
export DASHSCOPE_API_KEY="YOUR_API_KEY"

python batch_run_movieagent.py \
  --novels-dir /home/dancer/pro/novel2film/all_novel/new \
  --project-root /home/dancer/pro/novel2film/MovieAgent-main \
  --cuda-visible-devices 0 \
  --LLM gemini-3.1-pro-preview \
  --gen_model NanoBanana \
  --audio_model VALL-E \
  --talk_model Hallo2 \
  --Image2Video WAN27 \
  --skip-generate-if-exists \
  --skip-movieagent-if-final-exists \
  --continue-on-error
