#!/bin/bash
# 생성과 나란히 (2026-12-08 사용자: "병렬로 일하자. 문제 다 풀고 3봉찾는작업 시작하지 말고, 하드웨어 리소스가지고 3봉우리 측정하는거 해").
# 생성이 끝난 s1K 문제부터 바로: 희소도 수집(GPU, 한 문제씩) → 봉우리 세기(CPU 코어 SWEEP_PROCS 개, 뒤에서).
# 9문제가 다 생성되고 다 세어지면 sweep.py(인자 없이)로 합치고 layers.py 로 층 표·제안까지.
#   SLM_MODEL=Qwen/Qwen3-4B nohup bash slm-comparison/follow.sh > slm-comparison/calib/qwen3-4b/follow.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-.venv-kvpress/bin/python}
TAG=$(echo "${SLM_MODEL:-Qwen/Qwen3-1.7B}" | sed "s|.*/||" | tr A-Z a-z)
C=slm-comparison/calib/$TAG
N=$(ls calib/sparsity/s1k_llama8b_p15_masked/*.pt | wc -l | tr -d ' ')
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p "$C/phi" "$C/sweep"
while :; do
  for f in "$C"/gen/*.pt; do
    [ -e "$f" ] || continue
    p=$(basename "$f" .pt)
    [ $(( $(date +%s) - $(stat -f %m "$f") )) -lt 15 ] && continue            # 방금 쓰는 중일 수 있다
    if [ ! -e "$C/phi/$p.npz" ] && [ ! -e "$C/phi/.busy_$p" ]; then
      touch "$C/phi/.busy_$p"
      echo "$(date '+%H:%M') [$p] 희소도 수집"
      $PY slm-comparison/collect_phi.py --only "$p" 2>&1 | grep -v -i "warn\|loading\|materializ"
      rm -f "$C/phi/.busy_$p"
    fi
    if [ -e "$C/phi/$p.npz" ] && [ ! -e "$C/sweep/$p.csv" ] && [ ! -e "$C/sweep/$p.csv.part" ]; then
      echo "$(date '+%H:%M') [$p] 봉우리 세기 시작 (코어 ${SWEEP_PROCS:-8})"
      $PY slm-comparison/sweep.py --prob "$p" &
    fi
  done
  [ "$(ls "$C"/sweep/*.csv 2>/dev/null | wc -l | tr -d ' ')" -ge "$N" ] && break
  sleep 30
done
wait
echo "$(date '+%H:%M') $N문제 모두 희소도·봉우리 세기 끝 → 합치기·층 표"
$PY slm-comparison/sweep.py && $PY slm-comparison/layers.py 2>&1 | grep -v -i warn > "$C/layers.log"
echo "$(date '+%H:%M') 끝 ($C/layers.log)"
