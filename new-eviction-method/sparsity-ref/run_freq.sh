#!/bin/bash
# 맥북: '자주 본 토큰 남기기'(_freq) 실험 대기열 (2026-12-06 사용자 지시: 지금 돌던 실험이 끝나면 이어서 10문제 다).
# 이 Mac 에서 도는 실험(run_calib.py) 수가 SLOTS(기본 2: 메모리 48GB 에 8B 모델 둘) 미만이 되면 다음 문제를 시작한다.
#   그래서 먼저 돌던 것(run_mac_keep4 의 61번)이 끝나면 그 자리도 이어서 쓴다. 끝난 문제·돌고 있는 문제는 건너뛰므로 다시 불러도 된다.
# 장치: 모델은 Mac GPU(mps), KV 저장·어텐션·점수 기록은 CPU (C++ 커널 freq_attn.cpp, KV 헤드별로 나눠 돈다).
# 설정: 31번 층 투표 + 전환 때 4까지 + 예산 3000 일 때만 2·1·0 (run_vote31.sh 와 같다). 다른 것은 남길 토큰을 고르는 기준 하나다.
# 사용: mkdir -p new-eviction-method/sparsity-ref/run_mac_freq
#       nohup caffeinate -is bash new-eviction-method/sparsity-ref/run_freq.sh run_mac_freq 68 76 75 64 66 69 71 72 61 73 \
#         > new-eviction-method/sparsity-ref/run_mac_freq/queue.log 2>&1 &
#       68번이 맨 앞인 까닭: 짧고(약 7천 토큰), 같은 Mac 의 K-평균 실행(run_mac_keep4)과 처음 줄이기 전까지 글자가 같아야 해서 첫 확인이 된다.
#       결과: grep -h "ok=" new-eviction-method/sparsity-ref/run_mac_freq/log_*.txt     진행: tail -qn 1 new-eviction-method/sparsity-ref/run_mac_freq/log_*.txt
# 충전기를 꽂고 덮개를 열어 둔다: caffeinate 는 덮개를 닫아 드는 잠을 못 막는다 (배터리에서 닫으면 열 때까지 모든 실행이 멈췄다가 이어진다).
# 바꿀 값은 환경변수로: SLOTS=2 TFLOOR=4 FADE=0.8 SCORE=rate (rate: 본 비율, count: 흐려진 횟수 그대로). 값을 바꾸면 폴더도 바꾼다 (결과 파일 이름에 값이 안 들어간다).
# 대기열이 도는 동안에는 이 파일과 run_calib.py·real_buffer.py·freq_attn.* 을 고치지 않는다 (문제마다 새로 읽는다. 결과 줄의 code 가 읽은 코드의 지문이다).
cd "$(dirname "$0")/../.." || exit 1
OUT=new-eviction-method/sparsity-ref/$1; shift
SET=thinkv_strong_perlayer_each_decoding_buffer8_vote31_freq
mkdir -p "$OUT"
CFG="tfloor=${TFLOOR:-4} fade=${FADE:-0.8} score=${SCORE:-rate}"
if [ -e "$OUT/config.txt" ] && [ "$(cat "$OUT/config.txt")" != "$CFG" ]; then
  echo "이 폴더는 다른 설정($(cat "$OUT/config.txt"))의 결과다. 다른 폴더 이름을 준다"; exit 1
fi
echo "$CFG" > "$OUT/config.txt"
rm -f "$OUT/FAILED"
running() { pgrep -f "^[^ ]*python[^ ]* [^ ]*run_calib\.py --settings" | wc -l | tr -d ' '; }    # 실험만 센다 (명령줄에 이 글자가 들어 있을 뿐인 셸은 빼고)
busy() { pgrep -f "ids aime2024/$1 --out $OUT\$" > /dev/null; }                                    # 이 폴더로 이 문제가 지금 돌고 있다
finished() { grep -qs "\"aime2024/$1\"" "$OUT/$SET.jsonl"; }
run() {   # 문제 하나. 결과 줄이 없이 끝나면 실패로 적고, 시작한 지 10분 안에 죽었으면(다음 것도 같은 까닭으로 죽는다) 더 시작하지 않게 표시한다
  local t0=$SECONDS
  HF_HUB_OFFLINE=1 .venv-kvpress/bin/python new-eviction-method/sparsity-ref/run_calib.py --settings $SET --real4 \
    --budget 3000 --retain 91,64,45,32,23,16,11,8,6,4,2,1,0 --t-floor "${TFLOOR:-4}" --fade "${FADE:-0.8}" --score "${SCORE:-rate}" \
    --max-new 100000 --seeds 0 --limit 10 --ids "aime2024/$1" --out "$OUT" >> "$OUT/log_$1.txt" 2>&1
  finished "$1" && return
  echo "$(date '+%m-%d %H:%M') $1 번 실패: 결과 줄이 없다 ($OUT/log_$1.txt)"
  [ $((SECONDS - t0)) -lt 600 ] && touch "$OUT/FAILED"
}
for i in "$@"; do
  while [ "$(running)" -ge "${SLOTS:-2}" ] || busy "$i"; do sleep 30; done
  if [ -e "$OUT/FAILED" ]; then echo "$(date '+%m-%d %H:%M') 시작하자마자 죽은 실행이 있어 더 시작하지 않는다 (고친 뒤 같은 명령으로 다시 부르면 이어진다)"; break; fi
  if finished "$i"; then echo "$(date '+%m-%d %H:%M') $i 번은 이미 끝났다"; continue; fi
  echo "$(date '+%m-%d %H:%M') $i 번 시작"
  run "$i" &
  sleep 120                                # 모델을 올리는 동안 다음 것을 겹쳐 시작하지 않는다
done
wait
echo "$(date '+%m-%d %H:%M') 대기열 끝"
[ ! -e "$OUT/FAILED" ]
