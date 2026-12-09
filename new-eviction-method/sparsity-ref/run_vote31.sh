#!/bin/bash
# 31번 층 투표 + 전환(T 구간 닫힘) 때는 4 까지만, 그 아래(2·1·0)는 예산 3000 을 넘을 때만 (2026-12-05 21:10 ~ 22:10 사용자 지시).
# 진짜 2·4비트 저장. 서버(CUDA)는 모델·KV·어텐션 모두 GPU, Mac 은 모델 GPU(mps) + KV·어텐션 CPU (real_buffer.py).
# 사용: bash run_vote31.sh <결과 폴더> "<슬롯1 문제들>" "<슬롯2 문제들>" ...   슬롯마다 프로세스 하나가 문제를 차례로 푼다.
#   같은 문제가 이미 돌고 있으면 끝날 때까지 기다리고, 결과 파일에 이미 있으면 건너뛴다 (먼저 띄운 실행을 죽이지 않는다).
#   서버: nohup bash new-eviction-method/sparsity-ref/run_vote31.sh run_keep4 "64 61" "66 73" "75" "76" > new-eviction-method/sparsity-ref/run/run8.log 2>&1 &
#   Mac:  nohup caffeinate -is bash new-eviction-method/sparsity-ref/run_vote31.sh run_mac_keep4 "68 71 61" "69 72 73" > /dev/null 2>&1 &
cd "$(dirname "$0")/../.."
PY=$( [ -x .venv-kvpress/bin/python ] && echo .venv-kvpress/bin/python || echo python )
MODEL=$( [ -d /workspace/model ] && echo "--model /workspace/model" )
OUT=new-eviction-method/sparsity-ref/$1; shift
mkdir -p $OUT
slot() {
  for i in $1; do
    while pgrep -f "ids aime2024/$i --out $OUT" > /dev/null; do sleep 60; done
    grep -qs "\"aime2024/$i\"" $OUT/*.jsonl && continue
    $PY new-eviction-method/sparsity-ref/run_calib.py --settings thinkv_strong_perlayer_each_decoding_buffer8_vote31 --real4 \
      --budget 3000 --retain 91,64,45,32,23,16,11,8,6,4,2,1,0 --t-floor 4 --max-new 100000 --seeds 0 --limit 10 \
      --ids aime2024/$i --out $OUT $MODEL > $OUT/log_$i.txt 2>&1
  done
}
for s in "$@"; do slot "$s" & sleep 90; done     # 모델을 한꺼번에 올리지 않게 90초씩 띄운다
wait
