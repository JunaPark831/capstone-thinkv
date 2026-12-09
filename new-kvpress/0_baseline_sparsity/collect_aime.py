"""무압축으로 맞힌 AIME 풀이(solutions_aime/)를 모델에 다시 흘려 32개 층의 스텝별 희소도를 잰다(새로 생성하지 않는다).
재는 코드는 new-eviction-method/sparsity-ref/collect_phi_layers.py 것을 그대로 쓴다: 최근 256칸 창, 기준 두 가지(최댓값 max1, 상위 5개 평균 top5).
시작할 때 s1K 0000 을 같은 길로 재서 그쪽 저장값(phi/0000.npz)과 같은지 먼저 확인한다.

사용 (실제 8B 모델을 올린다. Mac 에서 몇 분):
  HF_HUB_OFFLINE=1 .venv-kvpress/bin/python new-kvpress/0_baseline_sparsity/collect_aime.py
결과: data_aime/{문제}.npz  (max1, top5: 32 × 스텝, float32. 창 안 칸이 16 미만인 맨 앞 스텝은 NaN)
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AttentionInterface, AttentionMaskInterface, AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import eager_mask

HERE = Path(__file__).resolve().parent
REF = HERE.parents[1] / "new-eviction-method/sparsity-ref"
sys.path[:0] = [str(HERE.parent), str(REF)]
import collect_phi_layers as C  # noqa: E402  (읽기만 한다: attn 이 층마다 OUT 에 희소도를 쌓는다)
import common  # noqa: E402


def measure(model, tok, r):
    """저장된 풀이 한 개 → [max1, top5], 각각 (32, 스텝)."""
    dev = next(model.parameters()).device
    seq, input_len = common.sequence(tok, r), int(r["input_len"])
    C.OUT.clear()
    pos, pkv = 0, None
    try:
        with torch.no_grad():
            while pos < len(seq):
                end = min(pos + 512, len(seq))
                if pos < input_len < end:
                    end = input_len                          # 프롬프트는 따로 통과시키고 재지 않는다
                C.STATE["on"] = pos >= input_len
                pkv = model(input_ids=seq[pos:end].view(1, -1).to(dev), past_key_values=pkv, use_cache=True).past_key_values
                pos = end
                if dev.type == "mps":
                    torch.mps.empty_cache()
    finally:
        C.STATE["on"] = False
    return [torch.stack([torch.cat([c[j] for c in C.OUT[L]]) for L in range(32)]).numpy() for j in (0, 1)]


def main():
    AttentionInterface.register("eager_phi", C.attn)
    AttentionMaskInterface.register("eager_phi", eager_mask)
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(common.MODEL)
    model = AutoModelForCausalLM.from_pretrained(common.MODEL, dtype=torch.bfloat16, device_map=dev, attn_implementation="eager_phi").eval()

    m1, t5 = measure(model, tok, torch.load(common.SRC / "0000.pt", weights_only=True))
    ref = np.load(REF / "phi/0000.npz")
    d = max(np.nanmax(np.abs(m1 - ref["max1"])), np.nanmax(np.abs(t5 - ref["top5"])))
    assert d < 0.02 and (np.isnan(m1) == np.isnan(ref["max1"])).all(), f"s1K 0000 이 저장값과 다르다 (최대 차이 {d})"
    print(f"확인: s1K 0000 을 다시 잰 값이 저장값과 같다 (최대 차이 {d:.4f})", flush=True)

    out = HERE / "data_aime"
    out.mkdir(exist_ok=True)
    for f in sorted((HERE.parent / "solutions_aime").glob("*.pt")):
        dst = out / f"{f.stem}.npz"
        if dst.exists():
            continue
        r = torch.load(f, weights_only=True)
        t0 = time.time()
        m1, t5 = measure(model, tok, r)
        assert m1.shape == t5.shape == (32, len(r["token_ids"]) - 1)
        np.savez_compressed(dst, max1=m1, top5=t5)
        print(f"[{f.stem}] {len(r['token_ids'])} 토큰, {(time.time() - t0) / 60:.1f}분", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
