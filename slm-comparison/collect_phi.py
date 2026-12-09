"""2단계: 1단계 생성 기록을 모델에 다시 흘려, 모든 층에서 스텝마다 희소도를 잰다 (새로 생성하지 않는다).
8B 의 collect_phi_layers.py(256칸)·collect_phi_full.py --win 512 와 같은 정의를 한 번에:
  창 g-(w-1) … g-8 (앞 4칸 제외), 행 = KV 그룹 안 쿼리 헤드 최댓값 → 창 안 softmax → KV 헤드 평균,
  희소도 = 기준(최댓값 또는 상위 5개 평균)의 1% 미만인 칸의 비율. 창 안 칸이 16 미만이면 NaN.
  python slm-comparison/collect_phi.py [--only 0000]       python slm-comparison/collect_phi.py --check   (모델 없이)
결과: calib/phi/{문제}.npz  키 w256_max1, w256_top5, w512_max1, w512_top5 : (층 수 × 스텝) float32
"""
import sys
import time

import common  # noqa: F401
import numpy as np
import torch

from common import GEN_DIR, INSTRUCTION, MODEL, PHI_DIR, REFS, WINDOWS, device, mask_off

OUT, STATE = {}, {"on": False}
KEYS = [f"w{w}_{r}" for w in WINDOWS for r in REFS]


def phis(q, k, scaling):
    """q (1,H,T,d), k (1,Hkv,n,d) → KEYS 순서로 (T,) 희소도."""
    H, Hkv, T, n = q.shape[1], k.shape[1], q.shape[2], k.shape[2]
    g = torch.arange(n - T, n, device=q.device)[:, None]
    pos = torch.arange(n, device=q.device)[None, :]
    lo = max(0, n - T - (max(WINDOWS) - 1))                                 # 가장 넓은 창이 닿는 가장 앞 위치 (그 앞은 계산하지 않는다)
    s = torch.matmul(q[0].view(Hkv, H // Hkv, T, -1), k[0, :, lo:].unsqueeze(1).transpose(-1, -2)) * scaling
    pooled, pos = s.float().amax(1), pos[:, lo:]                            # (Hkv, T, n-lo)
    out = []
    for w in WINDOWS:
        ok = (pos >= 4) & (pos <= g - 8) & (pos >= g - (w - 1))
        row = pooled.masked_fill(~ok, float("-inf")).softmax(-1).nan_to_num(0.0).mean(0).masked_fill(~ok, -1.0)
        cnt = ok.sum(-1)
        for r in REFS:
            ref = row.topk(5, -1).values.mean(-1, keepdim=True) if r == "top5" else row.amax(-1, keepdim=True)
            p = ((row < 0.01 * ref) & ok).sum(-1) / cnt.clamp_min(1)
            out.append(p.masked_fill(cnt < 16, float("nan")).cpu())
    return out


def attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward
    out, w = eager_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout)
    if STATE["on"]:
        OUT.setdefault(module.layer_idx, []).append(phis(query, key, scaling))
    return out, w


def check():
    """작은 무작위 입력: 직접 계산한 값과 같은지, 256칸 최댓값이 8B 쪽 thinkv.press.phi_win256_mid 와 같은지."""
    torch.manual_seed(0)
    q, k = torch.randn(1, 16, 3, 16), torch.randn(1, 8, 700, 16)
    got = phis(q, k, 0.25)
    for t in range(3):
        g = 697 + t
        for j, (w, r) in enumerate((w, r) for w in WINDOWS for r in REFS):
            lo = max(4, g - (w - 1))
            s = (q[0, :, t].view(8, 2, -1) @ k[0, :, lo:g - 8 + 1].transpose(-1, -2)) * 0.25
            row = s.amax(1).softmax(-1).mean(0)
            ref = row.topk(5).values.mean() if r == "top5" else row.amax()
            assert abs(got[j][t] - (row < 0.01 * ref).float().mean()) < 1e-6, (w, r, t)
    from thinkv.press import phi_win256_mid
    q1, k1 = torch.randn(1, 16, 1, 16), torch.randn(1, 8, 400, 16)
    assert abs(phis(q1, k1, 0.25)[0][0] - phi_win256_mid(q1, k1, 0.25)) < 1e-6
    assert all(x[0] != x[0] for x in phis(torch.randn(1, 16, 1, 16), torch.randn(1, 8, 20, 16), 0.25)), "창 안 칸이 16 미만이면 NaN"
    print("check ok: 네 가지 희소도가 직접 계산한 값과 같고, 256칸 최댓값은 8B 의 phi_win256_mid 와 같다")


def main():
    from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
    PHI_DIR.mkdir(parents=True, exist_ok=True)
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    dev = device()
    AttentionInterface.register("slm_phi", attn)
    mask_off()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=dev, attn_implementation="slm_phi")
    nL = model.config.num_hidden_layers
    for f in sorted(GEN_DIR.glob("*.pt"), key=lambda f: f.stat().st_size):
        dst = PHI_DIR / f"{f.stem}.npz"
        if (only and f.stem not in only) or dst.exists():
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
                pkv = model(input_ids=seq[pos:end].view(1, -1).to(dev), past_key_values=pkv, use_cache=True).past_key_values
                pos = end
                if dev == "mps":
                    torch.mps.empty_cache()
        STATE["on"] = False
        res = {name: torch.stack([torch.cat([c[j] for c in OUT[L]]) for L in range(nL)]).numpy() for j, name in enumerate(KEYS)}
        assert res[KEYS[0]].shape == (nL, len(ids) - 1)
        np.savez_compressed(dst, **res)
        print(f"[{f.stem}] {len(ids)} 토큰, {(time.time() - t0) / 60:.1f}분, " + ", ".join(f"{k} 평균 {np.nanmean(v):.3f}" for k, v in res.items()), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    check() if "--check" in sys.argv else main()
