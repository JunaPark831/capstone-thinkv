#!/bin/bash
# (run_group.sh 에 METHODS 를 더한 것. run_group.sh 대기열이 도는 중이라 그 파일을 못 고쳐 따로 뒀다. 끝나면 하나로 합친다)
# 맥북: '묶어서 고르기' 두 가지(이웃 조각 chunk4, 닮은 무리 clus32)를 한 대기열로 돌린다 (2026-12-06 사용자 지시:
#   "두가지 방법 모두 해보자. 가장 쉬운 5문제로만 지금 돌려봐. 메모리 누수났던거 고친코드로 돌려야해").
# 문제마다 두 방식을 차례로 넣어, 이 Mac 에서 도는 실험(run_calib.py) 수가 SLOTS(기본 2: 메모리 48GB 에 8B 모델 둘) 미만이면 다음 것을 시작한다.
#   대기열이 하나라 두 방식이 동시에 빈자리를 보고 셋이 뜨는 일이 없다. 끝난 것·돌고 있는 것은 건너뛰므로 다시 불러도 된다.
# 장치: 모델은 Mac GPU(mps), KV 저장·어텐션·점수 기록은 CPU. 설정은 run_freq.sh 와 같고(31번 층 투표, 전환 때 4까지, 예산 3000) 구간 안에서 누구를 남길지만 다르다.
# 상한은 32,768토큰(무압축 실행과 같다): 되풀이에 빠진 실행이 10만 토큰까지 가지 않게. 비교 상대(run_mac_keep4·run_keep4 의 K-평균)는 이 5문제를 16,047토큰 안에 끝냈다.
# 사용: nohup caffeinate -is bash new-eviction-method/sparsity-ref/run_group.sh run_mac_group 68 72 71 69 66 \
#         > new-eviction-method/sparsity-ref/run_mac_group/queue.log 2>&1 &
#       결과: grep -h "ok=" new-eviction-method/sparsity-ref/run_mac_group/log_*.txt     진행: tail -qn 1 new-eviction-method/sparsity-ref/run_mac_group/log_*.txt
# 충전기를 꽂고 덮개를 열어 둔다 (caffeinate 는 덮개를 닫아 드는 잠을 못 막는다).
# 대기열이 도는 동안에는 이 파일과 run_calib.py·real_buffer.py·freq_attn.*·ondevice/ventuno_cache.py 를 고치지 않는다 (문제마다 새로 읽는다. 결과 줄의 code 가 읽은 코드의 지문이다).
cd "$(dirname "$0")/../.." || exit 1
OUT=new-eviction-method/sparsity-ref/$1; shift
BASE=thinkv_strong_perlayer_each_decoding_buffer8_vote31_freq
MAXNEW=${MAXNEW:-32768}
mkdir -p "$OUT"
CFG="tfloor=4 fade=0.8 score=rate maxnew=$MAXNEW"
if [ -e "$OUT/config.txt" ] && [ "$(cat "$OUT/config.txt")" != "$CFG" ]; then
  echo "이 폴더는 다른 설정($(cat "$OUT/config.txt"))의 결과다. 다른 폴더 이름을 준다"; exit 1
fi
echo "$CFG" > "$OUT/config.txt"
rm -f "$OUT/FAILED"
running() { pgrep -f "^[^ ]*python[^ ]* [^ ]*run_calib\.py --settings" | wc -l | tr -d ' '; }    # 실험만 센다 (명령줄에 이 글자가 들어 있을 뿐인 셸은 빼고)
busy() { pgrep -f "settings ${BASE}_$1 .*--ids aime2024/$2 --out $OUT\$" > /dev/null; }             # 이 폴더로 이 방식·이 문제가 지금 돌고 있다
finished() { grep -qs "\"aime2024/$2\"" "$OUT/${BASE}_$1.jsonl"; }
run() {   # 방식 $1, 문제 $2. 결과 줄이 없이 끝나면 실패로 적고, 시작한 지 10분 안에 죽었으면 더 시작하지 않게 표시한다
  local t0=$SECONDS
  HF_HUB_OFFLINE=1 .venv-kvpress/bin/python new-eviction-method/sparsity-ref/run_calib.py --settings "${BASE}_$1" --real4 \
    --budget 3000 --retain 91,64,45,32,23,16,11,8,6,4,2,1,0 --t-floor 4 --fade 0.8 --score rate \
    --max-new "$MAXNEW" --seeds 0 --limit 10 --ids "aime2024/$2" --out "$OUT" >> "$OUT/log_$1_$2.txt" 2>&1
  finished "$1" "$2" && return
  echo "$(date '+%m-%d %H:%M') $1 $2 번 실패: 결과 줄이 없다 ($OUT/log_$1_$2.txt)"
  [ $((SECONDS - t0)) -lt 600 ] && touch "$OUT/FAILED"
}
# 한 바퀴씩 돌며 빈자리가 있으면 다음 것을 띄운다. 같은 실행이 다른 곳에서 돌고 있으면(busy) 기다리지 않고 다음 것으로 넘어간다.
#   도는 중에 문제를 더 넣으려면 번호를 $OUT/more.txt 에 한 줄씩 적는다 (다음 바퀴에 읽는다).
tried=" "
while :; do
  left=0
  for i in "$@" $(cat "$OUT/more.txt" 2>/dev/null); do
    for g in ${METHODS:-chunk4 clus32}; do   # METHODS=chunk4 처럼 주면 그 방식만
      finished "$g" "$i" && continue
      case "$tried" in *" $g:$i "*) busy "$g" "$i" && left=1; continue;; esac     # 이 대기열이 이미 한 번 띄운 것 (다시 띄우지 않는다)
      left=1
      busy "$g" "$i" && continue
      if [ -e "$OUT/FAILED" ]; then echo "$(date '+%m-%d %H:%M') 시작하자마자 죽은 실행이 있어 더 시작하지 않는다 (고친 뒤 같은 명령으로 다시 부르면 이어진다)"; break 3; fi
      [ "$(running)" -ge "${SLOTS:-2}" ] && continue
      echo "$(date '+%m-%d %H:%M') $g $i 번 시작"
      run "$g" "$i" &
      tried="$tried$g:$i "
      sleep 120                            # 모델을 올리는 동안 다음 것을 겹쳐 시작하지 않는다
    done
  done
  [ "$left" = 0 ] && break
  sleep 30
done
wait
echo "$(date '+%m-%d %H:%M') 대기열 끝"
[ ! -e "$OUT/FAILED" ]
