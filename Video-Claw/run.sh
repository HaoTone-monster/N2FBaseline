cd /home/dancer/pro/novel2film/AIGC-Claw/video-claw/video-claw

python run_novel_to_movie_api.py \
  --novel /home/dancer/pro/novel2film/all_novel/test/测试.txt \
  --style "吉卜力动画风格" \
  --episodes 1 \
  --ratio 16:9 \
  --resolution 1080P \
  --video-duration 5 \
  --skip-editing