"""6단계: 메모리 한계 측정. 8B 의 bound_check.py 와 같은 두 가지를 Qwen3-1.7B 크기로 (결과 해석은 docs/reports/memory_bound_check.md 참고).
  python slm-comparison/bound.py            (1) 기계 측정: 모델의 MLP 가중치 모양으로 벡터 B 개를 곱해 본다 (B 를 늘려도 시간이 같으면 메모리 한계)
                                      (2) KV 가 가중치와 같아지는 길이 표
  python slm-comparison/bound.py --runs     (3) 끝난 실행의 토큰당 시간·초당 연산량·실제 KV 바이트 (result/*.jsonl)
모델 가중치는 내려받지 않는다 (설정만 읽는다).
연산량은 어림: 토큰당 2 × (층 파라미터 + 출력층) + 어텐션 4 × 층 × 쿼리 헤드 × 헤드 차원 × 캐시 길이.
"""
import json
import statistics
import sys
import time

import common  # noqa: F401
import torch
from transformers import AutoConfig

from common import MODEL, RESULT_DIR, device, model_shape

CFG = AutoConfig.from_pretrained(MODEL)
L, HKV, D, TOK = model_shape(CFG)
H, HID, FF = CFG.num_attention_heads, CFG.hidden_size, CFG.intermediate_size
PARAMS = L * (HID * (H * D) * 2 + HID * (HKV * D) * 2 + 3 * HID * FF)      # 층마다 q·o, k·v, MLP 세 장 (정규화는 뺀다)
LM = CFG.vocab_size * HID                                                   # 마지막 출력층 (토큰마다 전부 읽는다)
W_BYTES, W_FLOP = 2 * (PARAMS + LM), 2 * (PARAMS + LM)


def attn_flop(ctx):
    return 4 * L * H * D * ctx


def machine():
    dev = device()
    sync = torch.cuda.synchronize if dev == "cuda" else torch.mps.synchronize if dev == "mps" else (lambda: None)
    dt = torch.bfloat16
    torch.manual_seed(0)
    Ws = [torch.randn(FF, HID, device=dev, dtype=dt) * 0.01 for _ in range(3 * L)]    # 1.7B 의 MLP 가중치 전부 (모양만)
    nbytes = sum(w.numel() * 2 for w in Ws)

    def med(fn, rounds=7):
        ts = []
        for r in range(rounds + 2):
            sync(); t = time.perf_counter(); fn(); sync()
            if r >= 2:
                ts.append(time.perf_counter() - t)
        return statistics.median(ts)

    print(f"장치 {dev} | MLP 가중치 {nbytes / 1e9:.2f}GB (모델 전체 약 {W_BYTES / 1e9:.2f}GB)")
    print("| 묶음 크기 B | 시간 | 읽기 속도 | 초당 연산량 | B=1 대비 |\n|---|---|---|---|---|")
    base = None
    for B in (1, 2, 4, 8, 16, 32, 64, 128):
        x = torch.randn(B, HID, device=dev, dtype=dt)
        t = med(lambda: [torch.nn.functional.linear(x, w) for w in Ws][-1].float().sum().item())
        base = base or t
        print(f"| {B} | {t * 1e3:.1f}ms | {nbytes / 1e9 / t:.0f} GB/s | {2 * nbytes / 2 * B / 1e9 / t:,.0f} GFLOP/s | {t / base:.2f}배 |")
    A, Bm = (torch.randn(4096, 4096, device=dev, dtype=dt) for _ in range(2))
    t = med(lambda: (A @ Bm).float().sum().item())
    print(f"행렬끼리 곱 4096³: 초당 {2 * 4096 ** 3 / 1e9 / t:,.0f} GFLOP (연산 한계의 천장)")
    print(f"\n토큰당 KV(16비트) {TOK / 1e3:.0f}KB, 가중치 {W_BYTES / 1e9:.2f}GB → 같아지는 길이 {W_BYTES / TOK:,.0f}토큰")
    print("| 캐시 길이 | KV | 가중치 대비 |\n|---|---|---|")
    for n in (3000, 8192, 16384, 32768, 65536):
        print(f"| {n:,} | {n * TOK / 1e9:.2f}GB | {n * TOK / W_BYTES:.0%} |")


def runs():
    print("| 방식 | 문제 | 정오 | 생성 토큰 | 토큰당 시간 | 평균 캐시 | 초당 연산량 | 토큰당 읽는 양(가중치+KV) | 실제 KV 최대 | 프로세스 메모리 |\n|---|---|---|---|---|---|---|---|---|---|")
    for f in sorted(RESULT_DIR.glob("*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            n, P = r["gen_len"], r["input_len"]
            ctx = r.get("mean_cache_len") or (P + n / 2)
            sec = r["seconds"] / max(n, 1)
            flop = W_FLOP + attn_flop(ctx)
            kv_read = ctx * TOK if r["method"] == "fullkv" else r.get("kv_bytes_live", ctx * TOK) * ctx / max(r.get("cache_len") or ctx, 1)
            kv = r.get("kv_bytes_alloc", r.get("kv_bytes_fullkv"))
            mem = r.get("cuda_peak_bytes") or r.get("footprint_peak_bytes")
            print(f"| {r['method']} | {r['id']} | {'O' if r['correct'] else 'X'} | {n:,} | {1e3 * sec:.0f}ms | {ctx:,.0f} | {flop / sec / 1e9:.0f} GFLOP/s | "
                  f"{(W_BYTES + kv_read) / 1e9:.2f}GB | {kv / 1e6:,.0f}MB | {mem / 1e9 if mem else float('nan'):.1f}GB |")


if __name__ == "__main__":
    runs() if "--runs" in sys.argv else machine()
