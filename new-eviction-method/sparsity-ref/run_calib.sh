#!/usr/bin/env bash
# 기존 캘리브레이션(24번 층) vs 새 캘리브레이션(7번 층, 상위 5개 평균) vs 주기 라벨 vs 무작위 라벨.
# 문제: 무압축이 맞히고 기존 ThinKV(예산 1024)가 틀린 6개. 예산 3000, 보존 단계 91…8 (1/√2씩, 바닥 8), 시드 0.
#   nohup bash new-eviction-method/sparsity-ref/run_calib.sh > calib7.log 2>&1 &
#   MODEL=/workspace/model nohup bash ...   (모델을 허깅페이스 대신 이 폴더에서 읽기)
# 결과: new-eviction-method/sparsity-ref/run/{thinkv_new_7,random,thinkv_24,periodic}.jsonl
#   thinkv_24·periodic 의 64·66·75·76번은 result_budget/b3000_r8 결과를 옮겨 둔 것이라 건너뛴다 (같은 코드·설정). 새로 도는 것은 16회.
# 프로세스 4개, 각 4회: (새 7번 층 + 기존 24번 층) × 문제 반쪽 2개, (무작위 + 주기) × 문제 반쪽 2개.
# 하나에 약 17GB라 빈 메모리 18GB 이상일 때 하나씩 띄운다 (80GB 카드면 4개 모두). 끝난 것은 건너뛰므로 다시 걸어도 된다.
# 진행: grep -h ok= new-eviction-method/sparsity-ref/run/run_*.log   (16줄이면 끝)
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=new-eviction-method/sparsity-ref/run
IDS=aime2024/64,aime2024/66,aime2024/68,aime2024/72,aime2024/75,aime2024/76
for S in thinkv_new_7,thinkv_24 random,periodic; do
  for k in 0 1; do
    while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt 18000 ]; do sleep 60; done
    nohup python new-eviction-method/sparsity-ref/run_calib.py --settings $S --budget 3000 --retain 91,64,45,32,23,16,11,8 \
      --seeds 0 --limit 10 --shard $k/2 --ids $IDS --out $OUT ${MODEL:+--model $MODEL} > $OUT/run_${S%%,*}_s$k.log 2>&1 &
    sleep 240                    # 모델이 다 올라간 뒤 빈 메모리를 다시 본다
  done
done
echo "4개 모두 띄웠다."
