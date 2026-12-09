"""새 CoT 구분 방법들이 같이 쓰는 부품.
- replay: 저장된 풀이를 모델에 그대로 다시 통과시키며(모델이 새로 쓰지 않는다) 방법별 값을 토큰마다 기록
- keyword_labels: 논문 표 7 키워드로 붙인 검증용 유형 라벨
- summarize / verdict: 값이 유형을 가르는지(AUC), 토큰마다 판정하면 얼마나 흔들리는지
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from transformers import AttentionInterface, AttentionMaskInterface
from transformers.masking_utils import eager_mask
from transformers.models.llama.modeling_llama import eager_attention_forward

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "calib/paper_calibration"))
from keyword_signal import auc, label_tokens, token_text  # noqa: E402  (기존 코드: 키워드 라벨, Mann–Whitney AUC)

SRC = ROOT / "calib/sparsity/s1k_llama8b_p15_masked"      # 저장된 풀이(s1K 9문제): problem, token_ids, input_len
MODEL = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
INSTRUCTION = "\nPlease reason step by step, and put your final answer within \\boxed{}."   # 저장된 풀이를 만들 때 쓴 지시문
METHODS = ["1_attention_distance", "2_prompt_mass", "3_next_token_entropy", "4_hidden_probe"]   # 재생으로 값을 기록하는 방법
STEP_DIM = {"attn": 2, "logits": 1, "hidden": 1}          # 기록 텐서에서 스텝(토큰) 축
ATTN = "eager_new_kvpress"
_HOOK = {"fn": None}


def _attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    out, w = eager_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
    if _HOOK["fn"]:
        _HOOK["fn"](w)
    return out, w


AttentionInterface.register(ATTN, _attn)
AttentionMaskInterface.register(ATTN, eager_mask)


def load_py(path):
    """숫자로 시작하는 폴더는 import 문으로 못 부르므로 파일 경로로 부른다."""
    path = Path(path)
    spec = importlib.util.spec_from_file_location(f"{path.parent.name}_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def method(name):
    m = load_py(HERE / name / "measure.py")
    m.NAME = name
    return m


def load_model(attn):
    """attn=True 면 어텐션 값을 꺼낼 수 있는 느린 경로로 올린다(방법 1·2에만 필요)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    kw = {"attn_implementation": ATTN} if attn else {}
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=dev, **kw).eval()
    return AutoTokenizer.from_pretrained(MODEL), model, dev


def sequence(tok, r):
    """저장된 기록 → 모델에 넣을 토큰열(프롬프트 + 생성 토큰, 마지막 생성 토큰은 입력으로 쓰이지 않으므로 뺀다)."""
    prompt = tok.apply_chat_template([{"role": "user", "content": r["problem"] + r.get("instruction", INSTRUCTION)}], tokenize=False,
                                     add_generation_prompt=True)
    inp = tok(prompt, return_tensors="pt").input_ids[0]
    assert len(inp) == r["input_len"], (len(inp), r["input_len"])
    return torch.cat([inp, r["token_ids"][:-1].to(inp.dtype)])


def replay(model, seq, input_len, methods, chunk=512):
    """생성 토큰이 입력으로 들어가는 자리에서만 잰다. 스텝 s = 생성 토큰 ids[s]를 읽는 순간(그 출력이 ids[s+1]을 예측).
    반환 {방법 이름: 텐서}. attn → (채널, 레이어, 스텝), logits → (채널, 스텝), hidden → (고른 레이어, 스텝, 차원)."""
    dev = next(model.parameters()).device
    attn = [m for m in methods if m.KIND == "attn"]
    want_hidden = any(m.KIND == "hidden" for m in methods)
    buf = {m.NAME: [] for m in methods}
    cur = {}

    def hook(w):                                             # 레이어마다 한 번 불린다. w: (1, 헤드, T, n)
        row = w[0].float().mean(0)                           # 헤드 평균 어텐션, 한 줄 = 토큰 하나
        g = torch.arange(row.shape[1] - row.shape[0], row.shape[1], device=row.device)   # 각 줄의 토큰 위치
        for m in attn:
            cur[m.NAME].append(m.measure(row, g, input_len).cpu())

    pos, pkv = 0, None
    try:
        with torch.no_grad():
            while pos < len(seq):
                end = min(pos + chunk, len(seq))
                if pos < input_len < end:
                    end = input_len                          # 프롬프트는 따로 통과시키고 재지 않는다
                on = pos >= input_len
                cur = {m.NAME: [] for m in attn}
                _HOOK["fn"] = hook if on and attn else None
                o = model(input_ids=seq[pos:end].view(1, -1).to(dev), past_key_values=pkv, use_cache=True,
                          output_hidden_states=on and want_hidden)
                pkv = o.past_key_values
                for m in methods if on else []:
                    if m.KIND == "attn":
                        buf[m.NAME].append(torch.stack(cur[m.NAME], 1))
                    else:
                        buf[m.NAME].append(m.measure(o.logits[0] if m.KIND == "logits" else o.hidden_states).cpu())
                pos = end
                if dev.type == "mps":
                    torch.mps.empty_cache()
    finally:
        _HOOK["fn"] = None
    return {m.NAME: torch.cat(buf[m.NAME], STEP_DIM[m.KIND]) for m in methods}


def keyword_labels(tok, ids, W=64):
    """스텝별 (라벨, 키워드에서 떨어진 토큰 수). 라벨: -1 미라벨, 0 실행, 1 추론, 2 전환. 키워드 토큰부터 W토큰 동안 그 유형.
    스텝 s = 토큰 ids[s] 이고 길이는 n-1 (replay 와 같은 정렬)."""
    text, starts, _ = token_text(tok, ids)
    lab = label_tokens(text, starts, len(ids), W, "A")[0]
    hit = np.flatnonzero(label_tokens(text, starts, len(ids), 1, "A")[0] >= 0)      # W=1 이면 키워드 토큰만 라벨된다
    s = np.arange(len(ids))
    dist = np.where(lab >= 0, s - hit[np.searchsorted(hit, s, side="right") - 1], -1) if len(hit) else np.full(len(ids), -1)
    return lab[:-1], dist[:-1]


PAIRS = {"TvsE": (2, 0), "RvsE": (1, 0), "TvsR": (2, 1)}     # (앞 유형, 뒤 유형): AUC > 0.5 면 앞 유형에서 값이 더 크다


def summarize(xs, labs):
    """값 하나(문제별 1차원 배열 목록)가 유형을 가르는가. 유형 쌍마다 AUC(0.5 = 구분 못 함)를 세 가지로:
    pooled 문제 합침, detrended 글 위치에 따른 추세(1025토큰 이동평균)를 뺀 뒤, per_problem_median 문제별 AUC의 중앙값.
    flip_rate: 전체 3분위수로 3등급을 나눠 토큰마다 판정할 때 다음 토큰에서 등급이 바뀌는 비율(무작위면 2/3)."""
    det = [x - uniform_filter1d(x, 1025, mode="nearest") for x in xs]
    out = {}
    for name, (p, n) in PAIRS.items():
        def take(arrs, k):
            return np.concatenate([a[l == k] for a, l in zip(arrs, labs)])
        per = [auc(x[l == p], x[l == n]) for x, l in zip(xs, labs) if (l == p).sum() >= 20 and (l == n).sum() >= 20]
        out[name] = {"pooled": auc(take(xs, p), take(xs, n)), "detrended": auc(take(det, p), take(det, n)),
                     "per_problem_median": float(np.median(per)) if per else None, "n_problems": len(per)}
    q = np.quantile(np.concatenate(xs), [1 / 3, 2 / 3])
    out["flip_rate"] = float(sum((np.diff(np.digitize(x, q)) != 0).sum() for x in xs) / sum(len(x) - 1 for x in xs))
    return out


def verdict(s):
    """미리 적어 둔 판정(README): 어느 유형 쌍이든 합친 AUC가 0.5에서 0.15 이상 벗어나고,
    문제별 중앙값이 같은 방향으로 0.10 이상, 위치 추세를 뺀 뒤에도 같은 방향으로 0.05 이상이면 '구분 신호 있음'."""
    for name in PAIRS:
        a = s[name]
        if None in (a["pooled"], a["detrended"], a["per_problem_median"]):
            continue
        d = 1 if a["pooled"] > 0.5 else -1
        if d * (a["pooled"] - 0.5) >= 0.15 and d * (a["per_problem_median"] - 0.5) >= 0.10 and d * (a["detrended"] - 0.5) >= 0.05:
            return True
    return False
