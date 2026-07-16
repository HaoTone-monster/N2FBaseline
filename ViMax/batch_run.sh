export GEMINI_API_KEY="YOUR_API_KEY"
python batch_run_txt_novels.py \
  --novel_dir /home/dancer/pro/novel2film/all_novel/new \
  --config_path configs/script2video.yaml \
  --output_root /home/dancer/pro/novel2film/Vimax/ViMax/final_output/new \
  --skip_existing \
  --final_video_glob "**/final_video.mp4"