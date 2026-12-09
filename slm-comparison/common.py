"""Qwen3-1.7B · Qwen3-4B 비교 실험의 공통 부분: 경로, 모델, 문제, 장치 (2026-12-08 사용자: "thinkv-kvpress/slm-1.7B 폴더 만들고 거기아래다가 다 코드 만들어" → 같은 날 "slm-1.7B말고 slm-comparison 이라고 바꿔줘").

순서 (README.md):
  1. gen_s1k.py     캘리브레이션용 생성 (s1K 9문제, 무압축)
  2. collect_phi.py 생성 기록을 다시 흘려 층마다·스텝마다 희소도 (256·512칸 창 × 최댓값·상위 5개 기준)
  3. sweep.py       KDE 폭을 훑으며 봉우리·골 세기 (모델 없음)
  4. layers.py      층 표 + ThinKV·이웃 조각 설정 제안 → 사람이 확정해 config.json
  5. run.py         AIME 2026 10문제 × (무압축, 논문 ThinKV, 이웃 조각), 실제 2·4비트 저장
  6. bound.py       메모리 한계 측정 (기계 측정 + 실행별 초당 연산량)
8B 쪽 코드(new-eviction-method/sparsity-ref, thinkv, ondevice, gpu4bit)는 가져다 쓰기만 하고 고치지 않는다.
"""
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SREF = ROOT / "new-eviction-method/sparsity-ref"
sys.path[:0] = [str(ROOT), str(ROOT / "thinkv/eval"), str(SREF)]

MODEL_ID = os.environ.get("SLM_MODEL", "Qwen/Qwen3-1.7B")   # Qwen3-4B 는 SLM_MODEL=Qwen/Qwen3-4B (2026-12-08 사용자: 같은 메모리 비교용)
_LOCAL = HERE / "models" / MODEL_ID.split("/")[-1]           # 사용자 2026-12-08: 두 모델을 slm-comparison/models 아래에 받아 둔다 (git 에는 넣지 않는다)
MODEL = str(_LOCAL) if (_LOCAL / "model.safetensors.index.json").exists() else MODEL_ID
S1K_SRC = ROOT / "calib/sparsity/s1k_llama8b_p15_masked"     # 8B 캘리브레이션과 같은 s1K 9문제 (문제 글만 쓴다)
INSTRUCTION = "\nPlease reason step by step, and put your final answer within \\boxed{}."   # 8B 캘리브레이션 생성 때와 같은 문구
TAG = MODEL_ID.split("/")[-1].lower()                         # qwen3-1.7b, qwen3-4b: 모델마다 캘리브레이션·설정·결과를 따로 둔다
CALIB = Path(os.environ.get("SLM_CALIB", HERE / "calib" / TAG))   # 검사 때는 다른 폴더로 (환경 변수 SLM_CALIB)
GEN_DIR = CALIB / "gen"               # 1. 생성 기록
PHI_DIR = CALIB / "phi"               # 2. 희소도
SWEEP_CSV = CALIB / "sweep.csv"       # 3. 봉우리·골
PROPOSAL = CALIB / "proposal.json"    # 4. 제안
CONFIG = HERE / f"config_{TAG}.json"  # 4. 사람이 확정한 설정 (run.py 가 읽는다)
RESULT_DIR = HERE / "result" / TAG
WINDOWS = (256, 512)
REFS = ("max1", "top5")
# 평가 문제 14개 = OOD 7 + ID 7 (2026-12-08 사용자: "OOD랑 ID로 구분을 하자. OOD 7문제 ID 7문제로 구분해서 평가하자",
# "8B가 풀었던 문제말고 2024년도의 아예 새로운걸 가져와야해"). 둘 다 시드 0 으로 뽑은 순서에서 앞 7개, 원래 시험에 그림이 있는 문제는 건너뛴다.
#   OOD: AIME 2026 (Qwen3 가 나온 2025년 4월 뒤의 시험). 시드 0 순서 28,13,25,14,2,9,17,16,… 에서 17번(그림 문제)을 건너뛰고 16번
#   ID : AIME 2024 (Qwen3 이전). 8B 실험이 쓴 15개(61,64,66,68,69,71,72,73,75,76,82,83,84,87,88)를 뺀 15개에서 시드 0 순서 앞 7개
OOD_IDS = (2, 9, 13, 14, 16, 25, 28)
ID_IDS = (60, 67, 74, 78, 85, 86, 89)
EVAL_IDS = tuple(f"aime2026/{i}" for i in OOD_IDS) + tuple(f"aime2024/{i}" for i in ID_IDS)


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def problems():
    """run_e4.problems() 와 같은 꼴의 문제 14개. unique_id = aime2026/{id} (OOD) · aime2024/{id} (ID), 'split' 칸에 OOD/ID."""
    from datasets import load_dataset
    tail = "\nRemember to put your final answer within \\boxed{}."
    out = []
    for ds, sp, year, ids, tag in (("math-ai/aime26", "test", 2026, OOD_IDS, "OOD"), ("HuggingFaceH4/aime_2024", "train", 2024, ID_IDS, "ID")):
        rows = {int(r["id"]): r for r in load_dataset(ds)[sp]}
        for i in ids:
            assert "figure" not in rows[i]["problem"].lower(), (year, i)
            out.append({"unique_id": f"aime{year}/{i}", "answer": str(rows[i]["answer"]), "split": tag, "question": rows[i]["problem"] + tail})
    return out


def model_shape(cfg):
    """층 수, KV 헤드 수, 헤드 차원, 토큰당 KV 바이트(16비트)."""
    d = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    L, hkv = cfg.num_hidden_layers, cfg.num_key_value_heads
    return L, hkv, d, L * 2 * hkv * d * 2


def load_config():
    if not CONFIG.exists():
        raise SystemExit(f"{CONFIG} 가 없다. 캘리브레이션(layers.py 의 제안)을 사람이 확정해 만들어야 한다 (README.md 4단계)")
    return json.loads(CONFIG.read_text())


def mask_off():
    """Mac GPU(mps) 누수 막기: 생성 스텝(쿼리 1개)에는 어텐션 마스크를 만들지 않는다. 값은 같다 (8B 에서 확인)."""
    from transformers import AttentionMaskInterface
    from transformers.masking_utils import eager_mask
    for name in ("eager_sparsity", "slm_fullkv", "slm_phi"):
        AttentionMaskInterface.register(name, lambda cache_position, **kw: None if cache_position.shape[0] == 1 else eager_mask(cache_position=cache_position, **kw))
