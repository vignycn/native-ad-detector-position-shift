#!/bin/zsh
# 本机补充实验（MiniLM）：逐句检测、外部数据 LLMAdBench 上的位置效应、少量目标数据。等留出实验结束后开始。
cd "$(dirname "$0")"
until grep -q "全部完成" logs/prompt-type.log 2>/dev/null; do sleep 60; done
export HF_HUB_OFFLINE=1
M=sentence-transformers/all-MiniLM-L6-v2
run() {
  echo "## $* $(date +%H:%M)"
  ../.venv/bin/python -I run.py "$@" 2>>logs/local2-raw.log | grep "^\[in-domain" || echo "运行失败，详见 logs/local2-raw.log"
}
pair() {  # 两个迁移方向各跑一次，其余参数原样传入
  run --data corpus/wgna24 --model $M --extra-test wgna25=corpus/wgna25 "$@"
  run --data corpus/wgna25 --model $M --extra-test wgna24=corpus/wgna24 "$@"
}
echo "# 一、逐句检测"
for S in 0 1 2 3 4; do
  if [ $S = 0 ]; then pair --seed $S --sentence-level --batch-size 32 --extra-test llmad=corpus/llmadbench --relocate
  else pair --seed $S --sentence-level --batch-size 32 --extra-test llmad=corpus/llmadbench; fi
done
echo "# 二、整段检测器在 LLMAdBench 上的位置效应（结果单独存放，不覆盖已有结果）"
for S in 0 1 2 3 4; do pair --seed $S --extra-test llmad=corpus/llmadbench --results-dir results-ext; done
echo "# 三、少量目标数据"
for K in 50 200 1000; do for S in 0 1 2 3 4; do
  run --data corpus/wgna24 --model $M --seed $S --extra-test wgna25=corpus/wgna25 --target-shots $K --target-data corpus/wgna25
  run --data corpus/wgna25 --model $M --seed $S --extra-test wgna24=corpus/wgna24 --target-shots $K --target-data corpus/wgna24
done; done
echo "全部完成 $(date +%H:%M)"
