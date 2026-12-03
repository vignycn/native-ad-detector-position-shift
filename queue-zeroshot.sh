#!/bin/bash
# 大模型零样本检测：不训练，只评测。用法：./queue-zeroshot.sh 模型名...
# 环境变量：PY 指定解释器；WAIT_LOG 指定要先等其跑完的队列日志（可选）。输出重定向由调用方负责。
cd "$(dirname "$0")" || exit 1
PY=${PY:-../.venv/bin/python}
if [ -n "$WAIT_LOG" ]; then until grep -q "全部完成" "$WAIT_LOG" 2>/dev/null; do sleep 60; done; fi
export HF_HUB_OFFLINE=1
mkdir -p logs
for M in "$@"; do
  echo "## zeroshot --model $M $(date +%H:%M)"
  if "$PY" -I zeroshot.py --model "$M" > "logs/zeroshot-raw-$$.log" 2>&1; then grep "^\[zeroshot" "logs/zeroshot-raw-$$.log"; else echo "运行失败，详见 logs/zeroshot-raw-$$.log"; fi
done
echo "全部完成 $(date +%H:%M)"
