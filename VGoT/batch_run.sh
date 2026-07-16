export DASHSCOPE_API_KEY="YOUR_API_KEY"

python batch_run.py \
  --input_dir /home/dancer/pro/novel2film/all_novel/new \
  --output_root /home/dancer/pro/novel2film/VideoGen-of-Thought/final_outputs/new \
  --script_path /home/dancer/pro/novel2film/VideoGen-of-Thought/scripts/videogen_of_thought_wan.py \
  --num_shot 25 \
  --wan_resolution 1080P \
  --wan_duration 5 \
  --skip_existing \
  --max_rounds 3
