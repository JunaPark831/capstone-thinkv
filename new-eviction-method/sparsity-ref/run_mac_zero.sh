#!/bin/zsh
# 맥북(CPU)에서 도는 실험 (2026-12-05 사용자 지시): 스텝마다 라벨 + 유형별 버퍼, 보존 단계를 0 까지, 최대 100,000토큰.
# 진짜 2·4비트 저장 + CPU 용 C++ 융합 커널 (real_buffer.py). 한 문제씩, 짧은 문제부터. 무압축도 틀리는 61·73번은 사용자 지시(12-05 16:07)로 넣었다.
# 66·73·75·76번은 사용자 지시(12-05 16:50)로 서버에서 돈다 (run_calib.py --real4, 결과 run_zero/). 맥북은 71 69 68 64 72 61.
# 사용: nohup caffeinate -is zsh new-eviction-method/sparsity-ref/run_mac_zero.sh > new-eviction-method/sparsity-ref/run_mac_zero/nohup.log 2>&1 &
#       진행 확인: grep -h ok= new-eviction-method/sparsity-ref/run_mac_zero/log_*.txt
cd "$(dirname "$0")/../.."
OUT=new-eviction-method/sparsity-ref/run_mac_zero
mkdir -p $OUT
if [ $# -eq 0 ]; then set -- 71 69 68 64 72 61; fi   # 문제 번호를 주면 그것만
for i in "$@"; do
  .venv-kvpress/bin/python new-eviction-method/sparsity-ref/run_calib.py --settings thinkv_strong_perlayer_each_decoding_buffer8 --real4 \
    --budget 3000 --retain 91,64,45,32,23,16,11,8,6,4,2,1,0 --max-new 100000 --seeds 0 --limit 10 --ids aime2024/$i --out $OUT > $OUT/log_$i.txt 2>&1
done
