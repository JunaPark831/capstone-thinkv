#!/bin/bash
# 5단계를 한 번에: 12문제(OOD = AIME 2026 6, ID = AIME 2024 6) × 6실행 = 72. (처음에는 14문제 84실행, 아래 IDS 주석 참고)
# 6실행 = 두 모델 × (무압축, 논문 ThinKV, TACK) (2026-12-08 사용자: "3*2이게 맞네. 그래야 제대로 된 비교를 할 수 있겠다" … "그냥 6개 다 하자").
#   문제 순서로, 한 문제의 여섯 실행을 이 순서로 띄운 뒤 다음 문제.
# 한 번에 SLOTS 개(기본 2)를 돌린다. 끝난 것·도는 것은 건너뛰므로 다시 불러도 된다.
#   cd thinkv-kvpress && nohup bash slm-comparison/run_all.sh > slm-comparison/result/queue.log 2>&1 &
#   일부만: RUNS="Qwen/Qwen3-1.7B:fullkv" bash slm-comparison/run_all.sh
#   진행: tail -qn 1 slm-comparison/result/*/log_*.txt     결과: grep -h "ok=" slm-comparison/result/*/log_*.txt
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-.venv-kvpress/bin/python}
# common.py 의 OOD 7 + ID 7. 2026-12-09 사용자: "ID한문제 OOD한문제 이렇게 번갈아 가면서 진행해줘" (OOD 2026/2 는 이미 시작돼 맨 앞)
# 2026-12-11 17:35 사용자: "문제가 너무 많다. OOD한개랑 ID한문제씩 빼자" → 아직 시작 안 한 맨 뒤 둘(OOD aime2026/28, ID aime2024/89)을 뺌. 12문제 × 6 = 72.
#   둘을 다시 넣으려면: IDS="aime2026/28 aime2024/89" bash slm-comparison/run_all.sh
IDS=${IDS:-"aime2026/2 aime2024/60 aime2026/9 aime2024/67 aime2026/13 aime2024/74 aime2026/14 aime2024/78 aime2026/16 aime2024/85 aime2026/25 aime2024/86"}
RUNS=${RUNS:-"Qwen/Qwen3-1.7B:fullkv Qwen/Qwen3-1.7B:thinkv Qwen/Qwen3-1.7B:tack Qwen/Qwen3-4B:fullkv Qwen/Qwen3-4B:thinkv Qwen/Qwen3-4B:tack"}
# 설정을 바꿔 다시 풀 때는 ROOT·BUDGET·RUNS 를 준다. 2026-12-13 ~ 14 에 4B 압축 두 방식을 예산 16,384 로 다시 풀었다(전환 규칙은 그대로):
#   ROOT=slm-comparison/result_b16384 BUDGET=16384 RUNS="Qwen/Qwen3-4B:thinkv Qwen/Qwen3-4B:tack" bash slm-comparison/run_all.sh
# BUDGET=0 은 퇴출 없음(실제 2·4비트 저장만). 2026-12-13 에 3분 돌리다 멈췄고 결과는 없다 (사용자: "퇴출을 끄지말고 완화").
ROOT=${ROOT:-slm-comparison/result}      # 결과 폴더. 설정을 바꿔 다시 풀 때는 다른 폴더로 (예산 3,000 결과를 덮어쓰지 않게)
running() { ls $ROOT/*/.busy_* 2>/dev/null | wc -l | tr -d ' '; }
for i in $IDS; do
  for r in $RUNS; do
    model=${r%%:*}; m=${r##*:}
    out=$ROOT/$(echo "${model##*/}" | tr A-Z a-z); mkdir -p "$out"
    lock="$out/.busy_${m}_${i/\//_}"
    grep -qs "\"id\": \"$i\"" "$out/$m.jsonl" && continue
    [ -e "$lock" ] && continue
    while [ "$(running)" -ge "${SLOTS:-2}" ]; do sleep 20; done
    echo "$(date '+%m-%d %H:%M') ${model##*/} $m $i 시작"
    touch "$lock"
    # 상한: 2026-12-09 20:00 사용자 "상한 3만대로 줄여" → 32,768 (그 전 실행은 65,536. 그 결과는 32,768 토큰에서 잘라 다시 채점한다)
    ( SLM_MODEL=$model HF_HUB_OFFLINE=1 $PY slm-comparison/run.py --method $m --ids $i --max-new ${MAXNEW:-32768} --budget ${BUDGET:-3000} --out "$out" >> "$out/log_${m}_${i/\//_}.txt" 2>&1; rm -f "$lock" ) &
    sleep 60          # 모델을 올리는 동안 겹쳐 시작하지 않는다
  done
done
wait
echo "$(date '+%m-%d %H:%M') 끝"
