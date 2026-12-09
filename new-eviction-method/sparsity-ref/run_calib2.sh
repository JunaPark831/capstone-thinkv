#!/usr/bin/env bash
# AIME 2024 앞 10문제, 예산 3000, 보존 단계 91…8 (퇴출 완화), 시드 0.
#   여러 층 판정 3개 (thinkv_max_30_top5_7, thinkv_vote8, thinkv_spread8u) × 10문제 = 30회
#   thinkv_24 는 run/thinkv_24.jsonl 에 이미 있는 6문제(64·66·68·72·75·76)를 건너뛰고 61·69·71·73번만 = 4회
# 61·73번은 무압축도 32K에서 잘려 틀린 문제.
#   MODEL=/workspace/model nohup bash new-eviction-method/sparsity-ref/run_calib2.sh > calib2.log 2>&1 &
# 프로세스 4개를 문제로 나눈다 (긴 61·73·75·76번을 하나씩, 어림 4~5시간). 각 프로세스가 4설정을 차례로.
# 하나에 약 17GB라 빈 메모리 18GB 이상일 때 하나씩 띄운다. 끝난 (설정, 문제)는 건너뛰므로 다시 걸어도 된다.
# 진행: grep -h ok= new-eviction-method/sparsity-ref/run/run2_*.log   (34줄이면 끝)
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=new-eviction-method/sparsity-ref/run
S=thinkv_24,thinkv_max_30_top5_7,thinkv_vote8,thinkv_spread8u
k=0
for IDS in aime2024/76,aime2024/68,aime2024/72 aime2024/75,aime2024/66,aime2024/64 aime2024/61,aime2024/69 aime2024/73,aime2024/71; do
  while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt 18000 ]; do sleep 60; done
  nohup python new-eviction-method/sparsity-ref/run_calib.py --settings $S --budget 3000 --retain 91,64,45,32,23,16,11,8 \
    --seeds 0 --limit 10 --ids $IDS --out $OUT ${MODEL:+--model $MODEL} > $OUT/run2_$k.log 2>&1 &
  k=$((k + 1))
  sleep 240                      # 모델이 다 올라간 뒤 빈 메모리를 다시 본다
done
echo "4개 모두 띄웠다."
