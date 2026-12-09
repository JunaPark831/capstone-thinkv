#!/usr/bin/env bash
# 퇴출 예산을 바꿔 다시 돌리기: ThinKV(유형별 양자화 + 퇴출), 퇴출만, 주기 라벨 × 예산 × 6문제 × 시드 0.
#   bash thinkv/run_budget.sh            (예산 2000 3000 → 프로세스 4개, 36회)
#   bash thinkv/run_budget.sh 1024       (다른 예산)
#   RETAIN=91,64,45,32,23,16,11,8 TAG=_r8 bash thinkv/run_budget.sh 1024   (보존 단계를 바꿔서, 결과 폴더 이름에 TAG 가 붙는다)
# 문제는 무압축(FullKV)이 맞히고 ThinKV(예산 1024)가 틀린 6개. 예산마다 문제를 둘로 나눠 프로세스 2개가 돈다.
# 결과: thinkv/result/result_budget/b{예산}_s{0,1}/{thinkv,tbe_only,periodic}.jsonl
# 끝난 문제는 건너뛰므로 멈췄다 다시 실행해도 된다. GPU 메모리는 프로세스당 약 17GB (80GB 카드에 4개까지).
set -euo pipefail
cd "$(dirname "$0")/.."
IDS=${IDS:-aime2024/64,aime2024/66,aime2024/68,aime2024/72,aime2024/75,aime2024/76}   # 바꾸려면 IDS=... 로
SETTINGS=${SETTINGS:-thinkv,tbe_only,periodic}
if [ $# -eq 0 ]; then set -- 2000 3000; fi
for b in "$@"; do
  for k in 0 1; do
    OUT=thinkv/result/result_budget/b${b}${TAG:-}_s$k
    mkdir -p $OUT
    nohup python thinkv/eval/run_e4.py --settings $SETTINGS --budget $b --shard $k/2 --seeds 0 --limit 10 --ids $IDS ${RETAIN:+--retain $RETAIN} ${REAL4:+--real4} --out $OUT > $OUT/run.log 2>&1 &
  done
done
echo "시작했다 (예산 $*). 진행: grep ok= thinkv/result/result_budget/*/run.log"
