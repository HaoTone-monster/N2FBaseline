export GEMINI_API_KEY="YOUR_API_KEY"
export DASHSCOPE_API_KEY="YOUR_API_KEY"
export ALIYUN_ACCESS_KEY_ID="YOUR_ALIYUN_ACCESS_KEY_ID"
export ALIYUN_ACCESS_KEY_SECRET="KEY"
export ALIYUN_APP_KEY="KEY"

python batch_run.py \
  --template_config configs/mm_story_agent_template.yaml \
  --novels_dir /home/dancer/pro/novel2film/all_novel/new \
  --output_root /home/dancer/pro/novel2film/mmstoryagent/MM_StoryAgent/final_outputs_change/new \
  --run_py run.py \
  --mode novel_path \
  --max_rounds 10