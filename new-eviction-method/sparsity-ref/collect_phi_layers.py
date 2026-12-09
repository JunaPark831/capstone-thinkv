"""32개 층 전부에서 스텝별 희소도를 두 기준으로 잰다: 최댓값의 1% (max1), 상위 5개 평균의 1% (top5).
collect_rows.py 와 같은 방식(저장된 생성 기록을 다시 흘림, 창 248칸)이되, 행은 버리고 희소도만 남긴다.
  HF_HUB_OFFLINE=1 .venv-kvpress/bin/python new-eviction-method/sparsity-ref/collect_phi_layers.py
결과: phi/{문제}.npz  (max1, top5: 32 × 스텝, float32. 창 안 칸이 16 미만인 맨 앞 스텝은 NaN — analyze.phi 와 같은 규칙)
"""
import time

import numpy as np
import torch
from transformers import AttentionInterface, AttentionMaskInterface, AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import eager_mask
from transformers.models.llama.modeling_llama import eager_attention_forward

from collect_rows import HERE, INSTRUCTION, MODEL, SRC, window_rows

OUT, STATE = {}, {"on": False}


def phis(rows):
    ok = ~rows.isnan()
    n = ok.sum(-1)
    top = rows.nan_to_num(-1).topk(5, -1).values
    res = []
    for ref in (top[:, :1], top.mean(-1, keepdim=True)):
        p = ((rows < 0.01 * ref) & ok).sum(-1) / n.clamp_min(1)
        res.append(p.masked_fill(n < 16, float("nan")))
    return res


def attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    out, w = eager_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
    if STATE["on"]:
        OUT.setdefault(module.layer_idx, []).append(phis(window_rows(query, key, scaling)))
    return out, w


def main():
    out = HERE / "phi"
    out.mkdir(exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    AttentionInterface.register("eager_phi", attn)
    AttentionMaskInterface.register("eager_phi", eager_mask)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=device, attn_implementation="eager_phi")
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
                end = min(pos + 512, len(seq))
                if pos < input_len < end:
                    end = input_len
                STATE["on"] = pos >= input_len
                pkv = model(input_ids=seq[pos:end].view(1, -1).to(device), past_key_values=pkv, use_cache=True).past_key_values
                pos = end
                if device == "mps":
                    torch.mps.empty_cache()
        STATE["on"] = False
        m1, t5 = (torch.stack([torch.cat([c[j] for c in OUT[L]]) for L in range(32)]).numpy() for j in (0, 1))
        assert m1.shape == (32, len(ids) - 1)
        saved = r["sparsity"][r["variants"].index("win256_mid@max1")].float().numpy()[:, :m1.shape[1]]
        d = np.nanmax(np.abs(m1 - saved))                 # 다시 잰 max1 이 예전 저장값과 같아야 한다
        np.savez_compressed(dst, max1=m1, top5=t5)
        print(f"[{f.stem}] {len(ids)} tok, {(time.time() - t0) / 60:.1f} min | max1 저장값과 최대 차이 {d:.4f}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
