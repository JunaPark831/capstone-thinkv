"""1단계: 캘리브레이션용 생성. 8B 캘리브레이션과 같은 s1K 9문제를 Qwen3-1.7B 로 무압축 생성해 토큰 열을 저장한다.
샘플링은 8B 와 같다 (온도 0.6, top-p 0.95, 시드 0). 상한 32,768.
  python slm-comparison/gen_s1k.py [--only 0000,0001] [--max-new 32768]
결과: calib/gen/{문제}.pt  {problem, token_ids(생성분), input_len, ended_by_eos, model_name, seconds}
문제마다 따로 저장하므로 여러 프로세스로 나눠 돌려도 된다 (--only).
"""
import argparse
import time

import common  # noqa: F401  (경로)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import GEN_DIR, INSTRUCTION, MODEL, S1K_SRC, device, mask_off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--max-new", type=int, default=32768)
    a = ap.parse_args()
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    dev = device()
    mask_off()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=dev, attn_implementation="sdpa")
    for f in sorted(S1K_SRC.glob("*.pt")):
        dst = GEN_DIR / f.name
        if (a.only and f.stem not in a.only.split(",")) or dst.exists():
            continue
        prob = torch.load(f, weights_only=False)["problem"]
        prompt = tok.apply_chat_template([{"role": "user", "content": prob + INSTRUCTION}], tokenize=False, add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt").to(dev)
        torch.manual_seed(0)
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=a.max_new, do_sample=True, temperature=0.6, top_p=0.95,
                                 eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id)
        ids = out[0, inp.input_ids.shape[1]:].cpu()
        torch.save({"problem": prob, "token_ids": ids, "input_len": int(inp.input_ids.shape[1]), "ended_by_eos": bool(ids[-1] == tok.eos_token_id),
                    "model_name": MODEL, "seconds": time.time() - t0, "max_new": a.max_new}, dst)
        print(f"[{f.stem}] {len(ids)} 토큰, {(time.time() - t0) / 60:.1f}분, eos {bool(ids[-1] == tok.eos_token_id)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
