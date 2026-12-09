#!/usr/bin/env bash
# GPU 서버에서, thinkv/ 와 new-eviction-method/ 를 올린 폴더(예: /workspace) 어디서든:
#   bash new-eviction-method/a-score-count/run_gpu.sh              # 예산 1024, 2000
#   bash new-eviction-method/a-score-count/run_gpu.sh 3000         # 예산을 직접 줄 때 (여러 개 가능)
#   MODEL=/workspace/model bash new-eviction-method/a-score-count/run_gpu.sh   # 모델을 허깅페이스 대신 이 폴더에서 읽기
# 예산마다 프로세스 2개: 새 방법(run.py)과 비교 기준인 기존 ThinKV 퇴출(run_thinkv.py). 둘 다 같은 8문제를 차례로 풀면서
# 퇴출 대상을 고르는 시간·메모리를 같이 적는다. 같은 GPU 에서 같은 시간에 도니까 시간을 같은 조건에서 비교할 수 있다.
# 먼저 짧은 시험 실행 둘(방법마다 3~4분, GPU 를 혼자 쓴다)이 통과해야 본 실행을 뒤에서 시작한다. 실패하면 거기서 멈추고 아무것도 시작하지 않는다.
# 프로세스 하나에 GPU 약 17GB. 다시 돌리면 끝난 문제는 건너뛰고 run.log 뒤에 이어 쓴다.
# 같은 GPU 에 다른 실험(thinkv/run_queue.sh)도 걸 때는 이 스크립트가 "모델을 다 올렸다"를 찍고 끝난 뒤에 건다.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${HF_HOME:-}" ] && [ -d /workspace/.hf_home ]; then export HF_HOME=/workspace/.hf_home; fi   # vast.ai 이미지는 모델을 여기에 받아 둔다
export HF_HOME="${HF_HOME:-/workspace/hf}"          # 둘 다 아니면 thinkv/setup_gpu.sh 의 기본 위치
A=new-eviction-method/a-score-count
if [ $# -eq 0 ]; then set -- 1024 2000; fi
NEED=$(( 17000 * 2 * $# + 2000 ))
M=${MODEL:+--model $MODEL}

gpu() {     # GPU 0 의 memory.free 또는 memory.used (MiB). 못 읽으면 아무것도 내지 않는다
  local v; v=$(nvidia-smi -i 0 --query-gpu=memory.$1 --format=csv,noheader,nounits 2>/dev/null) || v=
  v=${v//[[:space:]]/}
  if [[ "$v" =~ ^[0-9]+$ ]]; then echo "$v"; fi
}
room() {    # 자리가 모자라면 멈춘다. 억지로 띄우면 이미 돌고 있는 다른 실험이 메모리 부족으로 죽을 수 있다
  local free; free=$(gpu free)
  if [ -z "$free" ] || [ "$free" -lt "$NEED" ]; then
    echo "GPU 여유가 '${free}'MiB 로, 필요한 ${NEED}MiB 보다 적다(또는 읽지 못했다). 다른 실험이 끝난 뒤에 다시 돌리거나 예산을 하나만 줄 것(절반만 든다)."
    exit 1
  fi
}

room
python $A/run_thinkv.py --check                     # 서버의 thinkv/ 가 옛 사본이라 감쌀 곳이 없으면 여기서 멈춘다
python $A/run.py --smoke $M
T=$(mktemp -d)                                      # 기존 퇴출도 짧게 한 번: 혼자 돌 때의 고르는 시간이 찍힌다 (결과는 버린다)
python $A/run_thinkv.py --budget 512 --max-new 900 --ids aime2024/64 --out "$T" $M
rm -rf "$T"
room                                                # 시험 실행을 하는 사이에 다른 실험이 시작됐을 수 있다
export HF_HUB_DISABLE_PROGRESS_BARS=1               # 여기부터는 가중치 읽는 진행 막대를 끈다 (run.log 를 채우지 않게. 시험 실행은 화면에 보이게 둔다)
BASE=$(gpu used)

pids=()
for b in "$@"; do
  for m in run:b run_thinkv:thinkv_b; do            # 실행기:결과 폴더 앞머리
    OUT=$A/result/${m#*:}$b
    mkdir -p $OUT
    nohup python $A/${m%%:*}.py --budget $b --out $OUT $M >> $OUT/run.log 2>&1 &
    pids+=($!)
  done
done
echo "띄웠다 (예산 $*). 모델을 올리는 중이다(1~3분). 이 스크립트가 끝나기 전에는 같은 GPU 에 다른 실험을 걸지 말 것."

# 다 올릴 때까지 기다린다. 프로세스 하나가 모델을 다 올리면 GPU 사용량이 16GB 남짓 는다. 할 일이 없는 프로세스는 올렸다가 바로 끝난다
up=0; alive=${#pids[@]}
for _ in $(seq 90); do                              # 최대 15분
  sleep 10
  alive=0; for p in "${pids[@]}"; do if kill -0 "$p" 2>/dev/null; then alive=$((alive + 1)); fi; done
  u=$(gpu used); up=$(( (${u:-0} - ${BASE:-0}) / 15000 ))
  if [ "$up" -ge "$alive" ]; then break; fi
done
alive=0; bad=0                                      # 끝난 프로세스는 어떻게 끝났는지 본다 (0 이 아니면 오류)
for p in "${pids[@]}"; do
  if kill -0 "$p" 2>/dev/null; then alive=$((alive + 1)); else wait "$p" || bad=$((bad + 1)); fi
done
LOGS="$PWD/$A/result/*/run.log"
if [ "$bad" -gt 0 ]; then
  echo "띄운 프로세스 ${#pids[@]}개 중 ${bad}개가 오류로 끝났다(${alive}개는 돌고 있다). 확인:  tail -n 5 $LOGS"
  exit 1
elif [ "$alive" -eq 0 ]; then
  echo "띄운 프로세스가 모두 정상으로 끝났다. 남은 문제가 없었다:  wc -l $PWD/$A/result/*/*.jsonl"
elif [ "$up" -ge "$alive" ]; then
  echo "프로세스 ${alive}개가 모델을 다 올렸다. 이제 같은 GPU 에 다른 실험을 걸어도 된다. 진행 확인:  grep -h ok= $LOGS"
else
  echo "15분이 지났는데 ${alive}개 중 ${up}개만 올린 것으로 보인다(다른 실험이 같이 돌고 있으면 이 숫자는 맞지 않는다). 오류 확인:  tail -n 5 $LOGS"
fi
