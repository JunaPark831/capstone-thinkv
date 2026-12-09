# Qwen3-1.7B · Qwen3-4B 실험 (2026-12-08)

8B(DeepSeek-R1-Distill-Llama-8B)는 KV 가 가중치만큼 커지려면 12만 토큰이 필요해, KV 를 줄여도 메모리 한계가 거의 줄지 않았다(`docs/reports/memory_bound_check.md`).
Qwen3-1.7B 는 가중치 3.4GB 에 KV 115KB/토큰이라 **3만 토큰이면 KV 가 가중치만큼** 커진다. 같은 압축이 메모리 한계를 얼마나 줄이는지 이 모델로 잰다.

결정 사항 (사용자, 2026-12-08)

| 항목 | 내용 |
|---|---|
| 순서 | 8B 새 10문제가 끝난 뒤 → 캘리브레이션(8B 와 같은 방법) → 실험 |
| 방식 | 무압축, 논문 ThinKV 그대로, TACK (Thought-Aware Chunk Keeping, 예전 이름 "이웃 조각") |
| 문제 | 14개 = **OOD 7**: AIME 2026 (id 2·9·13·14·16·25·28, 두 모델이 나온 뒤의 시험) + **ID 7**: AIME 2024 (id 60·67·74·78·85·86·89, 8B 가 안 푼 것). 시드 0 순서 앞 7개, 그림 문제(2026/17)는 건너뜀. 결과는 OOD·ID 따로 본다 |
| 모델 | Qwen3-1.7B 와 Qwen3-4B (사용자: "4B모델 무압축도 넣어줘. 이거는 메모리 효율이랑 test time scaling관점을 위한 실험"). 1.7B 무압축이 최대 길이까지 생각할 때의 메모리(약 8GB)가 4B + 압축과 같다 |
| 실행 | 문제마다 6개: 두 모델 × (무압축, 논문 ThinKV, TACK) (사용자 2026-12-08 "그냥 6개 다 하자"). 14 × 6 = 84. 캘리브레이션은 두 모델 각각 |
| 예산 / 상한 | 3,000 / 65,536 (셋 다) |
| TACK 보존 | 91, 64, 45, 32, 23, 16, 11, 8, 7, 6, 5, 4, 3, 2, 1, 0, 전환 때 바닥 8 (사용자 2026-12-08. 8B 는 …8, 6, 4, 2, 1, 0 · 바닥 4). 키 스케일은 16토큰 묶음이 다 나가면 반납(저장소에 이미 있음) |
| 저장 | 실제 2·4비트 (가짜 양자화 금지) |

## 단계

두 모델은 `slm-comparison/models/Qwen3-1.7B`, `models/Qwen3-4B` 에 받아 두었다(git 제외). 그 폴더가 있으면 거기서 읽고, 없으면 Hugging Face 에서 받는다.

모든 명령은 저장소 맨 위(`thinkv-kvpress/`)에서. 4B 는 앞에 `SLM_MODEL=Qwen/Qwen3-4B` 를 붙인다. 캘리브레이션·설정·결과는 모델마다 따로 (`calib/<모델>/`, `config_<모델>.json`, `result/<모델>/`).

| 단계 | 명령 | 모델 | 걸리는 시간 (어림) |
|---|---|---|---|
| 1. 캘리브레이션용 생성 | `python slm-comparison/gen_s1k.py [--only 0000,0001]` | 올림 | 문제당 수 분 ~ 30분 |
| 2. 희소도 수집 | `python slm-comparison/collect_phi.py` | 올림 | 문제당 수 분 |
| 3. 봉우리·골 | `python slm-comparison/sweep.py` | 없음 | 수십 분 (CPU 코어 수에 따라) |
| 4. 층 표·제안 | `python slm-comparison/layers.py` → 사람이 확인 → `python slm-comparison/layers.py --accept` | 없음 | 바로 |
| 5. 실험 | `SLOTS=2 nohup bash slm-comparison/run_all.sh > slm-comparison/result/queue.log 2>&1 &` | 올림 | 반나절 ~ 하루 |
| 6. 메모리 한계 | `python slm-comparison/bound.py` (기계), `python slm-comparison/bound.py --runs` (실행별) | 없음 | 몇 초 |

- 4단계의 제안은 8B 에서 사람이 고른 방식을 규칙으로 옮긴 것이다. **확정은 사람이 한다.** 8B 때처럼 표를 보고 층을 빼거나 바꿀 수 있다(`config.json` 을 직접 고쳐도 된다).
  - 논문 ThinKV: 256칸 최댓값 기준에서 3봉 문제가 많은 층 4개(L*)의 **희소도 평균 하나**로 판정 (논문 4.1절). 평균으로 다시 KDE 를 훑어 문턱을 잡는다.
  - TACK: 8층 투표와 같은 꼴. 쓸만한(R·E·T 모두 10% 이상) 층에서 3봉 문제 수 → 골 흩어짐 순으로 8개.
- 5단계 결과: `slm-comparison/result/{fullkv,thinkv,tack}.jsonl` (생성 글, 정오, 토큰당 시간, 실제 KV 바이트, 프로세스 메모리).

## 검사 (모델을 내려받지 않는다)

```
python slm-comparison/collect_phi.py --check          # 희소도 정의가 8B 와 같은지
python slm-comparison/run.py --check [--device mps]   # 작은 무작위 Qwen3(28층·KV 헤드 8)로 세 방식을 400토큰씩 끝까지
```
2026-12-08 Mac 에서 CPU·mps 둘 다 통과. 3·4단계는 봉우리 셋을 심은 가짜 희소도로 돌려, 심은 층과 문턱(0.325/0.575)이 맞게 나오는 것을 확인했다.

## GPU 서버(vast.ai)에서

- 저장소와 가상환경(`requirements` + `triton`)을 올리고, 위 단계를 그대로. `run_all.sh` 의 `SLOTS` 를 메모리에 맞춰 4 ~ 8 로.
- **알려진 제약**
  - TACK 의 '어느 칸을 봤는지' 행은 C++ 커널이 CPU 용이라, GPU 에서는 매 스텝 캐시를 풀어 계산하는 예비 길로 돈다. 느리다. 제대로 재려면 GPU 커널을 따로 만들어야 한다.
  - 논문 ThinKV 의 GPU 길(Triton 어텐션 + `real_combo`)은 아직 GPU 에서 돌려 보지 않았다. 첫 실행에서 확인할 것.
  - 메모리 한계를 논문과 견줄 숫자는 GPU 서버에서 잰 것이 맞다(A100 메모리 대역폭 약 2TB/s, Mac 은 실측 140 ~ 180GB/s).

## 코드

| 파일 | 내용 |
|---|---|
| `common.py` | 경로, 모델 이름, AIME 2026 문제, 장치 |
| `gen_s1k.py` | 1단계 |
| `collect_phi.py` | 2단계 (256·512칸 × 최댓값·상위 5개, 모든 층) |
| `sweep.py` | 3단계 |
| `layers.py` | 4단계 |
| `run.py` | 5단계 (한 방식 × 문제 몇 개), `--check` |
| `run_all.sh` | 5단계 일괄 |
| `bound.py` | 6단계 |

8B 쪽 코드(`new-eviction-method/sparsity-ref/run_calib.py`·`real_buffer.py`·`real_combo.py`, `thinkv/`, `ondevice/`, `gpu4bit/`)는 가져다 쓰기만 하고 고치지 않는다. 논문 ThinKV 의 '평균 하나로 판정'은 `run.py` 의 `MeanEngine` 이 `real_combo` 엔진을 감싸서 한다.
