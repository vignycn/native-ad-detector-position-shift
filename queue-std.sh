#!/bin/bash
# 稳健性检查：用带预热的常见微调设置（线性预热加线性衰减、梯度裁剪）重新训练，含位置干预；五个种子、两个方向。
# 用法：./queue-std.sh 模型名...
# 环境变量：PY 指定解释器；WAIT_LOG 指定要先等其跑完的队列日志（可选）。输出重定向由调用方负责。
cd "$(dirname "$0")" || exit 1
PY=${PY:-../.venv/bin/python}
if [ -n "$WAIT_LOG" ]; then until grep -q "全部完成" "$WAIT_LOG" 2>/dev/null; do sleep 60; done; fi
export HF_HUB_OFFLINE=1
run() {
  echo "## $* $(date +%H:%M)"
  "$PY" -I run.py "$@" 2>&1 | tee -a logs/std-raw.log | grep "^\[in-domain" || echo "运行失败，详见 logs/std-raw.log"
}
for M in "$@"; do for S in 0 1 2 3 4; do
  run --data corpus/wgna24 --model "$M" --seed "$S" --extra-test wgna25=corpus/wgna25 --standard-recipe --relocate
  run --data corpus/wgna25 --model "$M" --seed "$S" --extra-test wgna24=corpus/wgna24 --standard-recipe --relocate
done; done
echo "全部完成 $(date +%H:%M)"
