#!/bin/bash
# 主设置下补跑两项只在 MiniLM 上做的实验：留出一种提示类型（含位置干预），以及标签平滑（两个方向）。按种子逐个推进。
# 用法：./queue-extra.sh
# 环境变量：PY 指定解释器；SEEDS 指定种子（默认 0–4）。输出重定向由调用方负责。
cd "$(dirname "$0")" || exit 1
PY=${PY:-../.venv/bin/python}
SEEDS=${SEEDS:-0 1 2 3 4}
M=sentence-transformers/all-MiniLM-L6-v2
export HF_HUB_OFFLINE=1
mkdir -p logs
run() {
  echo "## $* $(date +%H:%M)"
  "$PY" -I run.py "$@" --model $M --standard-recipe --results-dir results-std 2>&1 | tee -a "logs/extra-raw-$$.log" | grep "^\[" || echo "运行失败，详见 logs/extra-raw-$$.log"
}
for S in $SEEDS; do
  run --data corpus/wgna25 --seed "$S" --shift prompt_type --relocate
  run --data corpus/wgna24 --seed "$S" --extra-test wgna25=corpus/wgna25 --label-smoothing 0.1
  run --data corpus/wgna25 --seed "$S" --extra-test wgna24=corpus/wgna24 --label-smoothing 0.1
done
echo "全部完成 $(date +%H:%M)"
