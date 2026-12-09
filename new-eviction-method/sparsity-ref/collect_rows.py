"""희소도의 기준을 바꿔 보려고, 24번 층의 어텐션 행을 스텝마다 그대로 저장한다 (최근 256칸 창에서 앞 4칸·최근 8칸을 뺀 248칸).
새로 생성하지 않는다: calib/sparsity/s1k_llama8b_p15_masked 에 저장된 생성 기록(token_ids)을 512토큰씩 모델에 다시 흘린다.
행은 thinkv/press.py 의 phi_win256_mid 와 같은 순서로 만든다: KV 그룹 안 헤드 4개의 최댓값 → 창 안에서 softmax → 그룹 8개 평균.

사용 (실제 8B 모델을 올린다. Mac 에서 한 문제에 30초쯤, 9문제 전부면 5분쯤):
  HF_HUB_OFFLINE=1 .venv-kvpress/bin/python new-eviction-method/sparsity-ref/collect_rows.py [--only 0009]
결과: rows/{문제}.npz  (rows: 스텝 × 248, float32, 창 밖은 NaN. 열 j 는 질의 위치 g 에서 본 g-255+j 번째 토큰. 9문제 합쳐 약 120MB)
저장할 때마다, 이 행으로 다시 계산한 최댓값 기준 희소도가 예전에 저장한 값(win256_mid@max1, 24번 층)과 같은지 찍는다.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AttentionInterface, AttentionMaskInterface, AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import eager_mask
from transformers.models.llama.modeling_llama import eager_attention_forward

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "calib/sparsity/s1k_llama8b_p15_masked"
INSTRUCTION = "\nPlease reason step by step, and put your final answer within \\boxed{}."   # 수집 때와 같은 문구 (replay_masked.py)
MODEL = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
LAYER, W, SINK, LOCAL = 24, 256, 4, 8
ROWS, STATE = [], {"on": False}


def window_rows(q, k, scaling):
    """q (1,H,T,d), k (1,Hkv,n,d) → (T, 248) 행. 창 밖과 앞 4칸은 NaN."""
    H, Hkv, T, n = q.shape[1], k.shape[1], q.shape[2], k.shape[2]
    base = max(0, n - T - (W - 1))                                           # 이 묶음의 창들이 닿는 가장 앞 위치
    g = torch.arange(n - T, n, device=q.device)                              # 질의 토큰의 위치
    idx = g[:, None] - (W - 1) + torch.arange(W - LOCAL, device=q.device)    # g-255 … g-8
    ok = idx >= SINK
    s = torch.matmul(q[0].view(Hkv, H // Hkv, T, -1), k[0, :, base:].unsqueeze(1).transpose(-1, -2)) * scaling
    win = s.float().amax(1).gather(-1, (idx - base).clamp_min(0).expand(Hkv, -1, -1)).masked_fill(~ok, float("-inf"))
    return torch.softmax(win, -1).mean(0).masked_fill(~ok, float("nan")).cpu()


def phi_max(rows):
    """최댓값의 1% 미만인 칸의 비율 (지금 쓰는 정의)."""
    ok = ~rows.isnan()
    top = rows.nan_to_num(-1).amax(-1, keepdim=True)
    return ((rows < 0.01 * top) & ok).sum(-1) / ok.sum(-1)


def attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    out, w = eager_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
    if STATE["on"] and module.layer_idx == LAYER:
        ROWS.append(window_rows(query, key, scaling))
    return out, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--chunk", type=int, default=512)
    a = ap.parse_args()
    out = HERE / "rows"
    out.mkdir(exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    AttentionInterface.register("eager_rows", attn)
    AttentionMaskInterface.register("eager_rows", eager_mask)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=device, attn_implementation="eager_rows")
    files = sorted(SRC.glob("*.pt"), key=lambda f: f.stat().st_size)         # 짧은 것부터: 첫 대조가 빨리 나온다
    for f in files:
        dst = out / f"{f.stem}.npz"
        if (a.only and f.stem not in a.only.split(",")) or dst.exists():
            continue
        r = torch.load(f, weights_only=False)
        prompt = tok.apply_chat_template([{"role": "user", "content": r["problem"] + INSTRUCTION}], tokenize=False, add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt").input_ids[0]
        input_len, ids = int(r["input_len"]), r["token_ids"]
        assert inp.shape[0] == input_len
        seq = torch.cat([inp, ids[:-1].to(inp.dtype)])
        ROWS.clear()
        t0, pos, pkv = time.time(), 0, None
        with torch.no_grad():
            while pos < len(seq):
                end = min(pos + a.chunk, len(seq))
                if pos < input_len < end:
                    end = input_len                                          # 문제 글은 따로 한 번에 (재지 않는다)
                STATE["on"] = pos >= input_len
                pkv = model(input_ids=seq[pos:end].view(1, -1).to(device), past_key_values=pkv, use_cache=True).past_key_values
                pos = end
                if device == "mps":
                    torch.mps.empty_cache()
        STATE["on"] = False
        rows = torch.cat(ROWS, 0)
        assert rows.shape == (len(ids) - 1, W - LOCAL)
        saved = r["sparsity"][r["variants"].index("win256_mid@max1"), LAYER].float()
        d = (phi_max(rows) - saved).abs()
        np.savez_compressed(dst, rows=rows.numpy(), input_len=input_len, token_ids=ids.numpy())   # float16 으로 줄이면 문턱 근처 칸이 뒤집혀 희소도가 최대 0.008 달라진다
        dt = time.time() - t0
        print(f"[{f.stem}] {len(ids)} tok, {len(seq) / dt:.0f} tok/s, {dt / 60:.1f} min | 저장값과의 차이: 평균 {d.nanmean():.5f} 최대 {d.nan_to_num(0).max():.4f}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
