#!/bin/bash
# 전원·덮개 지킴이 (2026-12-07 19:25). 배터리로 돌거나 덮개가 닫히면 실험 프로세스를 멈춰 두고(STOP), 충전기가 꽂히고 덮개가 열리면 잇는다(CONT).
# 까닭: 2026-12-07 11:48 과 14:5x 에 충전기를 빼고 덮개를 닫자, 잠든 Mac 이 잠깐씩 깰 때마다 모델 두 개가 다시 돌아 안에서 과열됐고
# ('열 때문에 급히 잠듦' 147번·56번) 끝내 Mac 이 다시 켜지며 돌던 실행이 모두 죽었다. 멈춰 두면 깨어나도 열이 나지 않고, 메모리는 그대로라 이어서 돈다.
cd "$(dirname "$0")/../.." || exit 1     # 저장소 맨 위. 사용: nohup bash new-eviction-method/sparsity-ref/power_guard.sh &
LOG=new-eviction-method/sparsity-ref/run_test10/power_guard.log
PAUSE=new-eviction-method/sparsity-ref/run_test10/PAUSE
PAT="^[^ ]*python[^ ]* [^ ]*((run_calib|vote_variants)\.py --settings|slm-comparison/(gen_s1k|collect_phi|run)\.py)"
state=
while :; do
  ac=$(pmset -g batt | head -1 | grep -c "AC Power")
  lid=$(ioreg -r -k AppleClamshellState -d 4 | grep -c '"AppleClamshellState" = Yes')
  pct=$(pmset -g batt | grep -oE '[0-9]+%' | head -1 | tr -d '%')
  # 2026-12-08 00:00 사용자가 배터리로도 돌리라고 함("실험 계속 돌려줘"): 덮개가 열려 있으면 배터리로도 돌리고, 배터리가 20% 아래면 멈춘다. 덮개가 닫히면 언제나 멈춘다
  if [ "$lid" = 0 ] && { [ "$ac" = 1 ] || [ "${pct:-0}" -ge 20 ]; }; then want=run; else want=stop; fi
  [ -e "$PAUSE" ] && want=stop       # 사용자가 멈추라고 했을 때 (run_test10/PAUSE 파일이 있으면 무조건 멈춤)
  # HOLD_PIDS 에 적힌 것은 건드리지 않는다 (2026-12-08 s1K 생성 먼저).
  # 2026-12-09 고침: 예전엔 "|| pgrep" 때문에 멈춰 둔 것만 남으면 grep 이 빈 출력(종료 1)이라 전부 다시 골라 CONT 했다 (23:21 1.7B 무압축이 그렇게 풀림)
  H=new-eviction-method/sparsity-ref/run_test10/HOLD_PIDS
  if [ -s "$H" ]; then pids=$(pgrep -f "$PAT" | grep -vxF -f "$H"); else pids=$(pgrep -f "$PAT"); fi
  if [ -n "$pids" ]; then
    if [ "$want" = stop ]; then kill -STOP $pids 2>/dev/null; else kill -CONT $pids 2>/dev/null; fi
  fi
  if [ "$want" != "$state" ]; then
    echo "$(date '+%m-%d %H:%M:%S') $([ "$want" = run ] && echo '돌린다' || echo '멈춰 둔다')$([ -e "$PAUSE" ] && echo ' [사용자 요청으로 멈춤]') (충전기 $([ "$ac" = 1 ] && echo 연결 || echo 빠짐) 배터리 ${pct}%, 덮개 $([ "$lid" = 0 ] && echo 열림 || echo 닫힘), 실험 프로세스 $(echo $pids | wc -w | tr -d ' ')개)" >> $LOG
    state=$want
  fi
  sleep 5
done
