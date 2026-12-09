#!/usr/bin/env bash
# 퇴출 실험을, GPU에 자리가 날 때마다 한 묶음씩(프로세스 2개씩) 이어서 돌린다.
#   nohup bash thinkv/run_queue.sh > queue.log 2>&1 &
# 문제: ThinKV가 예산 2000·3000에서 모두 틀린 4개 (AIME 2024의 64, 66, 75, 76번). 설정: ThinKV, 주기 라벨. 시드 0.
# ① 예산 2000 + 보존 단계 91…8 (1/√2씩, 바닥 8) → result_budget/b2000_r8_s{0,1}
# ② 예산 3000 + 보존 단계 91…8                   → result_budget/b3000_r8_s{0,1}
# ③ 기준(논문 단계 64…4)에서 빠진 주기 라벨: 예산 2000의 4문제, 예산 3000의 75·76번 → result_budget/b{2000,3000}_s{0,1}
#    (ThinKV 기준은 이미 있다. 64·66번 예산 3000 주기 라벨도 이미 있어 건너뛴다)
# 끝난 문제는 건너뛰므로 서버가 꺼졌다 켜져도 이것만 다시 걸면 된다. run_budget.sh 를 직접 부르면 자리 확인 없이 뜬다.
# 프로세스 2개가 약 34GB를 쓰므로 빈 메모리가 36GB 이상일 때만 시작한다. 다른 실험이 GPU를 쓰고 있으면 기다린다.
# 진행: grep -h ok= thinkv/result/result_budget/*_r8_s*/run.log   (①② 16줄이면 끝)
set -euo pipefail
cd "$(dirname "$0")/.."
export IDS=aime2024/64,aime2024/66,aime2024/75,aime2024/76
start() {                        # 자리가 날 때까지 기다렸다가 띄우고, 모델이 다 올라갈 때까지 쉰다
  while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt 36000 ]; do sleep 60; done
  bash thinkv/run_budget.sh "$1"
  sleep 600
}
RETAIN=91,64,45,32,23,16,11,8 TAG=_r8 SETTINGS=thinkv,periodic start 2000
RETAIN=91,64,45,32,23,16,11,8 TAG=_r8 SETTINGS=thinkv,periodic start 3000
SETTINGS=periodic start 2000
SETTINGS=periodic start 3000
echo "모두 띄웠다."
