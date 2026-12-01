#!/bin/bash
# 对照实验：只用 200 条目标数据训练（不用原训练集），与"原训练集加 200 条目标数据"对比。
# 训练 2 轮（与其他实验设置相同，只有 25 步）和 20 轮（250 步，给够训练步数）各跑一遍。
# 用法：./queue-only.sh 模型名...
# 环境变量：PY 指定解释器；WAIT_LOG 指定要先等其跑完的队列日志（可选）。输出重定向由调用方负责。
cd "$(dirname "$0")" || exit 1
PY=${PY:-../.venv/bin/python}
if [ -n "$WAIT_LOG" ]; then until grep -q "全部完成" "$WAIT_LOG" 2>/dev/null; do sleep 60; done; fi
export HF_HUB_OFFLINE=1
run() {
  echo "## $* $(date +%H:%M)"
  "$PY" -I run.py "$@" 2>&1 | tee -a logs/only-raw.log | grep "^\[in-domain" || echo "运行失败，详见 logs/only-raw.log"
}
for M in "$@"; do for E in 2 20; do for S in 0 1 2 3 4; do
  run --data corpus/wgna24 --model "$M" --seed "$S" --extra-test wgna25=corpus/wgna25 --target-shots 200 --target-data corpus/wgna25 --target-only --epochs "$E"
  run --data corpus/wgna25 --model "$M" --seed "$S" --extra-test wgna24=corpus/wgna24 --target-shots 200 --target-data corpus/wgna24 --target-only --epochs "$E"
done; done; done
echo "全部完成 $(date +%H:%M)"
