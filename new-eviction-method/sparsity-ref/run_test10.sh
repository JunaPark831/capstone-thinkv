#!/bin/bash
# 맥북: 새 10문제(시험용)를 네 방식으로 푼다 (2026-12-06 사용자 지시:
#   "무압축, 8층투표, 이웃조각, 2층판정 이렇게 4가지 방식으로 새로운 10문제 풀어보게 하자. fullkv는 상한을 3만대 나머지는 13만대로").
# 문제: problems.json 의 11 ~ 20번째 (2024년 82·83·84·87·88, 2025년 1·4·6·8·9). 개발용 10문제(61 ~ 76)와 겹치지 않는다.
# 방식과 조건 (개발용 실행과 같다. 상한만 사용자 지시대로):
#   chunk4  이웃 조각  …_vote31_freq_chunk4  실제 2·4비트 저장, 예산 3000, 보존 91…4 (예산을 넘으면 2·1·0), 상한 131,072
#   vote8   8층 투표   thinkv_vote8          실제 2·4비트 저장 (vote_variants.py, real_combo.py), 예산 3000, 보존 91…8, 상한 131,072
#   two     2층 판정   thinkv_max_30_top5_7  실제 2·4비트 저장, 예산 3000, 보존 91…8, 상한 131,072
#   2026-12-06 23:45 부터 vote8·two 도 실제 저장이다 (사용자: "8층투표랑 2층판정도 실제 2 4비트로 묶어서 저장하게 해", "앞으로 가짜양자화는 절대 하지마").
#   그 전에 가짜 양자화로 끝난 82·83번의 vote8·two 결과는 사용자 지시로 그대로 둔다 (결과 줄에 real4 가 없는 것이 가짜 양자화다).
#   fullkv  무압축     fullkv                상한 32,768. --no-decode-mask (Mac GPU 에서 길이가 느는 마스크가 새지 않게. 값은 같다)
# 2026-12-07 13:10 부터 압축 방식의 상한은 65,536 이다 (사용자: "상한을 그냥 2의 16승까지만 하자. 너무 많다"). 그 전에 끝난 실행은 상한 131,072 로 돈 것이다
#   (65,536 전에 스스로 끝난 것은 상한과 무관하고, 넘긴 것은 이웃 조각 87번 73,909토큰 오답·8층 투표 83번 131,072 잘림 둘이다).
# SKIP=" vote8:aime2024/87 " 처럼 주면 그 실행은 띄우지 않는다 (run_test10/derived.json 에 적은 것: 다시 돌리지 않고 진행 기록으로 결과를 정한 실행).
# 2026-12-07 20:15: 88번을 빼고 문제 목록의 다음 문제(21번째, 2025년 11번)를 넣었다 (사용자: "88번건너뛰고 다음문제 풀자", "88번 대신에 다른문제 가져와").
#   88번은 압축 방식이 3만 ~ 4만 5천 토큰을 쓰고도 못 끝냈고 Mac 재시작으로 세 번 죽었다. 끝난 결과는 없다.
# 자리(SLOTS, 기본 2)가 나면 문제 순서로 가장 앞선 것을 띄운다 (한 문제의 네 방식 → 다음 문제. 사용자 지시 2026-12-06).
# 단, 한 방식은 한 번에 하나만 돈다 (사용자 2026-12-07: "다른 프로세스가 8층투표를 풀고 있다면 8층투표 건너뛰고 진행해. 풀고있던게 끝나면 걔가 이어서 받아서 풀게해"). 같은 실행이 돌고 있으면 건너뛰고, 끝난 것은 다시 하지 않는다 (다시 불러도 된다).
# 사용: nohup caffeinate -is bash new-eviction-method/sparsity-ref/run_test10.sh run_test10 > new-eviction-method/sparsity-ref/run_test10/queue.log 2>&1 &
#       방식을 고르려면 METHODS="chunk4 vote8" 처럼, 문제를 고르려면 IDS="aime2024/82 aime2025/1" 처럼 준다.
#       결과: grep -h "ok=" new-eviction-method/sparsity-ref/run_test10/log_*.txt     진행: tail -qn 1 new-eviction-method/sparsity-ref/run_test10/log_*.txt
# 충전기를 꽂고 덮개를 열어 둔다. 대기열이 도는 동안 run_calib.py·vote_variants.py·real_combo.py·real_buffer.py·freq_attn.*·ondevice/ventuno_cache.py 와 이 파일을 고치지 않는다.
cd "$(dirname "$0")/../.." || exit 1
OUT=new-eviction-method/sparsity-ref/$1
BASE=thinkv_strong_perlayer_each_decoding_buffer8_vote31_freq
IDS=${IDS:-aime2024/82 aime2024/83 aime2024/84 aime2024/87 aime2025/1 aime2025/4 aime2025/6 aime2025/8 aime2025/9 aime2025/11}
mkdir -p "$OUT"
CFG="chunk4/vote8/two maxnew=65536 fullkv maxnew=32768 budget=3000 nomask=${NOMASK:-0}"
if [ -e "$OUT/config.txt" ] && [ "$(cat "$OUT/config.txt")" != "$CFG" ]; then
  echo "이 폴더는 다른 설정($(cat "$OUT/config.txt"))의 결과다. 다른 폴더 이름을 준다"; exit 1
fi
echo "$CFG" > "$OUT/config.txt"
rm -f "$OUT/FAILED"
setting() { case $1 in chunk4) echo "${BASE}_chunk4";; vote8) echo thinkv_vote8;; two) echo thinkv_max_30_top5_7;; fullkv) echo fullkv;; esac; }
opts() {    # 방식마다 run_calib.py 에 주는 값
  case $1 in
    chunk4) echo "--real4 --budget 3000 --retain 91,64,45,32,23,16,11,8,6,4,2,1,0 --t-floor 4 --fade 0.8 --score rate --max-new 65536";;
    vote8|two) echo "--real4 --budget 3000 --retain 91,64,45,32,23,16,11,8 --max-new 65536";;
    fullkv) echo "--no-decode-mask --max-new 32768";;
  esac
}
script() { case $1 in vote8|two|fullkv) echo vote_variants.py;; *) echo run_calib.py;; esac; }    # 구간 단위 여러 층 판정의 실제 저장은 vote_variants.py 가 띄운다. 무압축도 거기로 띄워 진행 줄(512토큰마다)을 남긴다 (2026-12-07)
running() { pgrep -f "^[^ ]*python[^ ]* [^ ]*(run_calib|vote_variants)\.py --settings" | wc -l | tr -d ' '; }    # 이 Mac 에서 도는 실험 수 (다른 대기열 것도 센다)
busy() { pgrep -f "settings $(setting "$1") .*--ids $2 --out $OUT\$" > /dev/null; }
mbusy() { pgrep -f "settings $(setting "$1") " > /dev/null; }      # 이 방식의 실행이 (어느 문제든) 돌고 있다
finished() { grep -qs "\"$2\"" "$OUT/$(setting "$1").jsonl"; }
run() {   # 방식 $1, 문제 $2 (예: aime2025/1). 결과 줄이 없이 끝나면 실패로 적고, 시작한 지 10분 안에 죽었으면 더 시작하지 않게 표시한다
  local t0=$SECONDS
  # shellcheck disable=SC2046
  HF_HUB_OFFLINE=1 .venv-kvpress/bin/python "new-eviction-method/sparsity-ref/$(script "$1")" --settings "$(setting "$1")" $(opts "$1") \
    --seeds 0 --limit 30 --ids "$2" --out "$OUT" >> "$OUT/log_$1_${2/\//_}.txt" 2>&1
  finished "$1" "$2" && return
  echo "$(date '+%m-%d %H:%M') $1 $2 실패: 결과 줄이 없다 ($OUT/log_$1_${2/\//_}.txt)"
  [ $((SECONDS - t0)) -lt 600 ] && touch "$OUT/FAILED"
}
tried=" "
while :; do      # 매번 처음부터 훑어 '문제 순서 → 방식 순서'로 가장 앞선 것 하나만 띄운다 (자리가 난 순간 훑던 자리의 것을 띄우면 순서를 건너뛴다. 2026-12-06 23:01 에 그렇게 88번이 먼저 떴다)
  left=0; next=
  for i in $IDS; do
    for g in ${METHODS:-chunk4 vote8 two fullkv}; do
      finished "$g" "$i" && continue
      case "${SKIP:-}" in *" $g:$i "*) continue;; esac
      if busy "$g" "$i"; then left=1; continue; fi
      case "$tried" in *" $g:$i "*) continue;; esac     # 이 대기열이 띄웠는데 결과 없이 끝난 것 (다시 띄우지 않는다)
      left=1
      mbusy "$g" && continue                             # 한 방식은 한 번에 하나: 그 방식이 다른 문제를 풀고 있으면 건너뛰고, 끝나면 그 방식의 다음 문제를 잇는다 (사용자 지시 2026-12-07)
      [ -z "$next" ] && next="$g $i"
    done
  done
  [ "$left" = 0 ] && break
  if [ -n "$next" ] && [ "$(running)" -lt "${SLOTS:-2}" ]; then
    if [ -e "$OUT/FAILED" ]; then echo "$(date '+%m-%d %H:%M') 시작하자마자 죽은 실행이 있어 더 시작하지 않는다 (고친 뒤 같은 명령으로 다시 부르면 이어진다)"; break; fi
    echo "$(date '+%m-%d %H:%M') $next 시작"
    # shellcheck disable=SC2086
    run $next &
    tried="$tried${next/ /:} "
    sleep 120                              # 모델을 올리는 동안 다음 것을 겹쳐 시작하지 않는다
  else
    sleep 30
  fi
done
wait
echo "$(date '+%m-%d %H:%M') 대기열 끝"
[ ! -e "$OUT/FAILED" ]
