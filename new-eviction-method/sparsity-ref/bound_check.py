"""이 Mac 에서 '토큰 하나 만들기'가 메모리 한계인지 연산 한계인지 본다 (2026-12-06 사용자: "여기서 아직 메모리바운드에 속하는지 확인해볼래?").
결과와 해석은 docs/reports/memory_bound_check.md. 모델은 올리지 않는다.

  python new-eviction-method/sparsity-ref/bound_check.py                  GPU(mps)에서 몇 초: 디코딩 모양 계산을 묶음 크기 B 를 바꿔 가며 잰다
  python new-eviction-method/sparsity-ref/bound_check.py --runs run_test10   끝난 실행의 초당 연산량 (결과 파일만 읽는다)

(1) 디코딩과 같은 모양: 큰 가중치 더미(약 1.75GB, bf16)를 벡터 B개에 차례로 곱한다. 읽는 바이트는 B 와 무관하고 연산량은 B 배다.
    메모리 한계면 B 를 늘려도 시간이 거의 그대로, 연산 한계면 B 배로 는다.
(2) 연산 한계의 천장: 4096×4096 행렬끼리 곱하기 (바이트당 연산이 아주 많아 메모리가 발목을 잡지 않는다).
"""
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent


def gpu(dev="mps"):
    import torch
    dt = torch.bfloat16                                   # 모델과 같은 자료형
    sync = torch.mps.synchronize
    torch.manual_seed(0)
    Ws = [torch.randn(14336, 4096, device=dev, dtype=dt) * 0.01 for _ in range(16)]     # Llama-8B 의 MLP 가중치 모양 16장
    nbytes, nparam = sum(w.numel() * 2 for w in Ws), sum(w.numel() for w in Ws)

    def med(fn, rounds=7):                                # 처음 두 번은 버리고 중앙값
        ts = []
        for r in range(rounds + 2):
            sync(); t = time.perf_counter(); fn(); sync()
            if r >= 2:
                ts.append(time.perf_counter() - t)
        return statistics.median(ts)

    def stream(x):
        for w in Ws:
            y = torch.nn.functional.linear(x, w)
        return y.float().sum().item()

    print(f"가중치 더미 {nbytes / 1e9:.2f}GB, B=1 일 때 연산 {2 * nparam / 1e9:.2f} GFLOP (바이트당 1 FLOP)")
    print("| 묶음 크기 B | 걸린 시간 | 읽기 속도 | 초당 연산량 | B=1 대비 시간 |\n|---|---|---|---|---|")
    base = None
    for B in (1, 2, 4, 8, 16, 32, 64, 128):
        x = torch.randn(B, 4096, device=dev, dtype=dt)
        t = med(lambda: stream(x)); base = base or t
        print(f"| {B} | {t * 1e3:.1f}ms | {nbytes / 1e9 / t:.0f} GB/s | {2 * nparam * B / 1e9 / t:,.0f} GFLOP/s | {t / base:.2f}배 |")
    A, Bm = (torch.randn(4096, 4096, device=dev, dtype=dt) for _ in range(2))
    t = med(lambda: (A @ Bm).float().sum().item())
    print(f"행렬끼리 곱 4096³: {t * 1e3:.1f}ms, 초당 {2 * 4096**3 / 1e9 / t:,.0f} GFLOP (연산 한계의 천장에 가까운 값)")


def runs(folder, ceil=16325e9):
    """끝난 실행의 초당 연산량. 연산량 세는 식은 measure_cost.py 것. 가짜 양자화로 돈 실행(8층 투표·2층 판정의 82·83번)은 가중치 + 어텐션만 센다(어림값).
    ceil 은 gpu() 가 잰 행렬곱 천장 (2026-12-06 M5 Pro, 실험 둘과 겹친 상태). 가중치 읽기 = 토큰마다 읽는 가중치(bf16, W_FLOPS 와 숫자가 같다) ÷ 시간."""
    sys.path.insert(0, str(HERE))
    from measure_cost import FULL, HKV, D, LAYERS, PACK, PHI, QUANT, W_FLOPS, WINS, kmeans_flops
    TOK = LAYERS * 2 * HKV * D * 2                        # 무압축(16비트)에서 토큰 하나의 K+V 바이트
    names = {"fullkv": "무압축", "thinkv_vote8": "8층 투표", "thinkv_max_30_top5_7": "2층 판정"}
    print("| 문제 | 실행 | 생성 토큰 | 총 연산량 | 걸린 시간 | 초당 연산량 | 천장 대비 | 가중치 읽기 | 토큰당 시간 | KV 최대 |\n|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for f in sorted((HERE / folder).glob("*.jsonl")):
        for l in open(f):
            r = json.loads(l); n, P = r["gen_len"], r["input_len"]
            name = names.get(r["setting"], "이웃 조각" if r["setting"].endswith("chunk4") else r["setting"])
            if r["setting"] == "fullkv":
                per, kv = W_FLOPS + LAYERS * FULL * (P + (n + 1) / 2), f"{r['cache_len'] * TOK / 1e6:,.0f}MB"
            elif "kv_bytes_alloc" in r:                              # 실제 2·4비트 저장 (층마다 계획이 따로면 층 수로 가중한 평균 캐시)
                nbar = sum(r["band_layers"][L] * r["mean_cache_bands"][L] for L in r["band_layers"]) / LAYERS if "band_layers" in r else r["mean_cache_len"]
                k = r.get("kmeans") or {"sum_nk": 0, "sum_n": 0}
                per = W_FLOPS + LAYERS * (nbar * PACK - (P + r["waiting_rows_mean"]) * (PACK - FULL)) + sum(w - 8 for w in WINS) * PHI + LAYERS * QUANT + kmeans_flops(k["sum_nk"], k["sum_n"]) / n
                kv = f"{r['kv_bytes_alloc'] / 1e6:,.0f}MB"
            else:
                per, kv = W_FLOPS + LAYERS * FULL * r["mean_cache_len"], "재지 않음"
            rows.append((r["id"], name, f"| {r['id'].replace('aime', '').replace('/', '년 ')}번 | {name} | {n:,} | {per * n / 1e12:.1f} TFLOP | {r['seconds']:,.0f}초 | {per * n / r['seconds'] / 1e9:.0f} GFLOP/s | "
                         f"{per * n / r['seconds'] / ceil:.2%} | {n * W_FLOPS / r['seconds'] / 1e9:.0f} GB/s | {1e3 * r['seconds'] / n:.0f}ms | {kv} |"))
    print("\n".join(x[2] for x in sorted(rows)))
    print(f"\n토큰마다 읽는 가중치 {W_FLOPS / 1e9:.2f}GB, 무압축 KV 는 토큰당 {TOK / 1e3:.0f}KB (가중치와 같아지는 길이 {W_FLOPS / TOK:,.0f}토큰)")
    print("| 무압축 길이 | KV | 가중치 대비 |\n|---|---|---|")
    for n in (7324, 13750, 32768, 131072):
        print(f"| {n:,}토큰 | {n * TOK / 1e9:.2f}GB | {n * TOK / W_FLOPS:.0%} |")


if __name__ == "__main__":
    if "--runs" in sys.argv:
        runs(sys.argv[sys.argv.index("--runs") + 1])
    else:
        gpu()
