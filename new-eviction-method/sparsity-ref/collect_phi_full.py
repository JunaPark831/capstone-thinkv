"""전체 문맥 희소도: 상위 5개 평균의 1% 기준, 32개 층, 스텝마다. collect_phi_layers.py 와 같고 창만 다르다.
  full_mid    : 위치 4 … g-8   (지금 정의 win256_mid 에서 '최근 256칸' 제한만 뺀 것. 주 결과)
  full_nosink : 위치 1 … g     (예전 캘리브레이션 변형 full_nosink 와 같은 범위. 참고)
g = 지금 생성하는 토큰의 위치(자기 자신 포함). 행 = KV 그룹 안 헤드 4개 최댓값 → 범위 안 softmax → 그룹 8개 평균.
  HF_HUB_OFFLINE=1 .venv-kvpress/bin/python new-eviction-method/sparsity-ref/collect_phi_full.py
결과: phi_full/{문제}.npz (full_mid, full_nosink: 32 × 스텝, float32. 범위 안 칸이 16 미만인 스텝은 NaN)
  --win 512 : 창 g-511 … g-8 (win256_mid 를 512칸으로 넓힌 것), 기준 max1·top5 둘 다 → phi_win512/{문제}.npz (max1, top5)
"""
import sys
import time

import numpy as np
import torch
from transformers import AttentionInterface, AttentionMaskInterface, AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import eager_mask
from transformers.models.llama.modeling_llama import eager_attention_forward

from collect_rows import HERE, INSTRUCTION, MODEL, SRC

OUT, STATE = {}, {"on": False}
WIN = int(sys.argv[sys.argv.index("--win") + 1]) if "--win" in sys.argv else None
# 이름: (앞에서 뺄 칸 수, 끝에서 뺄 칸 수, 창 길이(None=전체), 기준)
VARIANTS = ({"max1": (4, 8, WIN, "max"), "top5": (4, 8, WIN, "top5")} if WIN else
            {"full_mid": (4, 8, None, "top5"), "full_nosink": (1, 0, None, "top5")})
OUTDIR = f"phi_win{WIN}" if WIN else "phi_full"


def phis(q, k, scaling):
    """q (1,H,T,d), k (1,Hkv,n,d) → 변형마다 (T,) 희소도."""
    H, Hkv, T, n = q.shape[1], k.shape[1], q.shape[2], k.shape[2]
    g = torch.arange(n - T, n, device=q.device)[:, None]                   # 질의 위치
    pos = torch.arange(n, device=q.device)[None, :]
    s = torch.matmul(q[0].view(Hkv, H // Hkv, T, -1), k[0].unsqueeze(1).transpose(-1, -2)) * scaling
    pooled = s.float().amax(1)                                             # (Hkv, T, n)
    out = []
    for lo, hi, w, how in VARIANTS.values():
        ok = (pos >= lo) & (pos <= g - hi)                                 # (T, n)
        if w:
            ok &= pos >= g - (w - 1)                                       # win256_mid 와 같은 꼴: g-(w-1) … g-8
        row = pooled.masked_fill(~ok, float("-inf")).softmax(-1).mean(0).masked_fill(~ok, -1.0)
        ref = row.topk(5, -1).values.mean(-1, keepdim=True) if how == "top5" else row.amax(-1, keepdim=True)
        cnt = ok.sum(-1)
        p = ((row < 0.01 * ref) & ok).sum(-1) / cnt.clamp_min(1)
        out.append(p.masked_fill(cnt < 16, float("nan")).cpu())
    return out


def attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    out, w = eager_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
    if STATE["on"]:
        OUT.setdefault(module.layer_idx, []).append(phis(query, key, scaling))
    return out, w


def check():
    """작은 무작위 입력: full_mid 가 직접 계산한 값과 같은지."""
    torch.manual_seed(0)
    q, k = torch.randn(1, 32, 3, 16), torch.randn(1, 8, 60, 16)
    got = phis(q, k, 0.25)
    for t in range(3):
        g = 57 + t
        lo = max(4, g - (WIN - 1)) if WIN else 4
        s = (q[0, :, t].view(8, 4, -1) @ k[0, :, lo:g - 8 + 1].transpose(-1, -2)) * 0.25
        row = s.amax(1).softmax(-1).mean(0)
        if WIN:
            assert abs(got[0][t] - (row < 0.01 * row.amax()).float().mean()) < 1e-6
            assert abs(got[1][t] - (row < 0.01 * row.topk(5).values.mean()).float().mean()) < 1e-6
        else:
            assert abs(got[0][t] - (row < 0.01 * row.topk(5).values.mean()).float().mean()) < 1e-6
    if WIN == 256:   # thinkv/press.py 의 phi_win256_mid 와 같아야 한다
        import os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
        from thinkv.press import phi_win256_mid
        q1, k1 = torch.randn(1, 32, 1, 16), torch.randn(1, 8, 400, 16)
        assert abs(phis(q1, k1, 0.25)[0][0] - phi_win256_mid(q1, k1, 0.25)) < 1e-6
    print("check ok", WIN)


def main():
    out = HERE / OUTDIR
    out.mkdir(exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    AttentionInterface.register("eager_phi_full", attn)
    AttentionMaskInterface.register("eager_phi_full", eager_mask)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=device, attn_implementation="eager_phi_full")
    for f in sorted(SRC.glob("*.pt"), key=lambda f: f.stat().st_size):
        dst = out / f"{f.stem}.npz"
        if dst.exists():
            continue
        r = torch.load(f, weights_only=False)
        prompt = tok.apply_chat_template([{"role": "user", "content": r["problem"] + INSTRUCTION}], tokenize=False, add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt").input_ids[0]
        input_len, ids = int(r["input_len"]), r["token_ids"]
        assert inp.shape[0] == input_len
        seq = torch.cat([inp, ids[:-1].to(inp.dtype)])
        OUT.clear()
        t0, pos, pkv = time.time(), 0, None
        with torch.no_grad():
            while pos < len(seq):
                end = min(pos + 256, len(seq))
                if pos < input_len < end:
                    end = input_len
                STATE["on"] = pos >= input_len
                pkv = model(input_ids=seq[pos:end].view(1, -1).to(device), past_key_values=pkv, use_cache=True).past_key_values
                pos = end
                torch.mps.empty_cache()
        STATE["on"] = False
        res = {name: torch.stack([torch.cat([c[j] for c in OUT[L]]) for L in range(32)]).numpy() for j, name in enumerate(VARIANTS)}
        assert res[next(iter(VARIANTS))].shape == (32, len(ids) - 1)
        np.savez_compressed(dst, **res)
        print(f"[{f.stem}] {len(ids)} tok, {(time.time() - t0) / 60:.1f} min, {next(iter(VARIANTS))} 평균 {np.nanmean(res[next(iter(VARIANTS))]):.3f}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    check() if "--check" in sys.argv else main()
