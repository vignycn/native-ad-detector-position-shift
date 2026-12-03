#!/bin/bash
# 以带预热的常见微调设置为主设置，在同一台机器上重跑全部主实验；按种子逐个推进，每个种子内依次跑各个模型、两个方向。
# 用法：./queue-rerun.sh 模型名...
# 环境变量：PY 指定解释器；SEEDS 指定种子（默认 0–4）；WS_MODELS 为要额外做"空白归一化训练"的模型名的正则（默认只有 ModernBERT 和 DeBERTa，
# 另两个模型的分词器不区分空白的种类）；WAIT_LOG 指定要先等其跑完的队列日志（可选）。已有结果的运行会跳过，队列中断后可以直接重新执行。
# 输出重定向由调用方负责。
cd "$(dirname "$0")" || exit 1
PY=${PY:-../.venv/bin/python}
SEEDS=${SEEDS:-0 1 2 3 4}
WS_MODELS=${WS_MODELS:-ModernBERT|deberta}
if [ -n "$WAIT_LOG" ]; then until grep -q "全部完成" "$WAIT_LOG" 2>/dev/null; do sleep 60; done; fi
export HF_HUB_OFFLINE=1
mkdir -p logs
run() {
  echo "## $* $(date +%H:%M)"
  "$PY" -I run.py "$@" --standard-recipe --skip-existing --results-dir results-std 2>&1 | tee -a "logs/rerun-raw-$$.log" | grep "^\[in-domain" | grep -v "@" || echo "运行失败，详见 logs/rerun-raw-$$.log"
}
for S in $SEEDS; do for M in "$@"; do for PAIR in "wgna24 wgna25" "wgna25 wgna24"; do
  SRC=${PAIR% *}; TGT=${PAIR#* }
  BASE="--data corpus/$SRC --model $M --seed $S --extra-test $TGT=corpus/$TGT"
  EXT="--extra-test llmad=corpus/llmadbench --relocate"
  run $BASE $EXT --target-data corpus/$TGT --then-target-shots 50 200 1000 --then-epochs 10
  run $BASE $EXT --augment-position
  run $BASE $EXT --sentence-level --batch-size 32
  for K in 50 200 1000; do
    run $BASE --relocate --target-shots $K --target-data corpus/$TGT
    run $BASE --target-shots $K --target-data corpus/$TGT --target-only --epochs 20
  done
  if echo "$M" | grep -q -E "$WS_MODELS"; then run $BASE --relocate --collapse-whitespace; fi
done; done; done
echo "全部完成 $(date +%H:%M)"
