#!/usr/bin/env bash
# 양자화만(퇴출 없음) 다시 돌리기: 설정 3개 × 5문제 × 시드 0, 설정마다 프로세스 하나.  bash thinkv/run_quant5.sh
# 문제는 무압축(FullKV)이 맞힌 것 중 앞 5개. 결과: thinkv/result/result_quant5/{tbq_only,uniform4,kivi2}.jsonl
# 끝난 (설정, 문제)는 건너뛰므로 멈췄다 다시 실행해도 된다. GPU 메모리는 프로세스당 약 20GB.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=thinkv/result/result_quant5
IDS=aime2024/64,aime2024/66,aime2024/68,aime2024/69,aime2024/71
mkdir -p $OUT
for s in tbq_only uniform4 kivi2; do
  nohup python thinkv/eval/run_e4.py --settings $s --seeds 0 --limit 10 --ids $IDS --out $OUT > $OUT/$s.log 2>&1 &
done
echo "시작했다. 진행: grep -h ok= $OUT/*.log"
