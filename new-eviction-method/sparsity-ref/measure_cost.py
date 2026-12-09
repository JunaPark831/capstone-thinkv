"""버퍼 방식 + 진짜 2·4비트 저장의 비용 (2026-12-05 사용자 지시: 메모리 절약, 토큰 하나 만드는 시간, 연산량, 메모리에 묶이는지·CPU 에 묶이는지).

  python measure_cost.py bench  [--out run_mac_zero/bench_bound.json]    이 기계의 한계와 단계별 속도를 잰다 (모델을 올리지 않는다. 몇 분)
  python measure_cost.py report run_mac_zero/<설정>.jsonl [--bench ...]  실행 결과 줄에서 표(마크다운)를 낸다

재는 것과 세는 것
  메모리  잰 값. 엔진이 잡아 둔 바이트(real_buffer.RealBuffer.stats). 무압축은 같은 길이를 16비트로 뒀을 때의 계산값.
  시간    잰 값. 스텝 시작 시각의 차(real_buffer.timing). 모델 전체 + 샘플링이 들어간다.
  연산량  센 값. 아래 식에 실행이 남긴 캐시 길이·퇴출 횟수를 넣는다. 정수 풀기·형 변환은 부동소수 연산이 아니라 들어가지 않는다.
  묶임    같은 계산을 '데이터가 캐시에 있을 때'와 '메모리에서 새로 읽을 때' 두 번 돌린다. 새로 읽을 때 느려지고 그때 읽는 속도가
          기계 한계(큰 배열 읽기·복사)에 가까우면 메모리에 묶인 것(memory bound), 두 속도가 같으면 계산에 묶인 것(CPU bound).
          실제 실행에서는 토큰 하나마다 가중치 15GB 가 지나가므로 층마다 KV 는 늘 '새로 읽는' 상태다.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
HQ, HKV, D, LAYERS, HID, MLP, VOCAB, G = 32, 8, 128, 32, 4096, 14336, 128256, 16     # DeepSeek-R1-Distill-Llama-8B (config.json)
R = HQ // HKV
W_PARAMS = LAYERS * (2 * HID * HID + 2 * HKV * D * HID + 3 * MLP * HID) + VOCAB * HID   # 토큰 하나에 곱해지는 가중치 수 (임베딩 표는 한 줄만 읽어서 뺀다)
W_FLOPS = W_BYTES = 2 * W_PARAMS                          # 가중치 하나에 곱 1 + 합 1, bf16 이라 2바이트. 정규화·활성 함수는 0.03% 라 뺀다
# 어텐션: 토큰 하나 × 층 하나 (ondevice/ventuno_attn.cpp 의 루프 그대로)
FULL = 2 * HQ * D + 2 * HQ * D + 5 * HQ                   # 점수 내적 + 값 누적 + softmax(최댓값·빼기·exp·합·나누기)
PACK = FULL + 2 * HKV * (D // G) * (3 + R)                # 압축 토큰: + 값 스케일(16채널마다) + 키 스케일(묶음마다 q 에 미리 곱함, 토큰당으로 나눈 값)
WINS = (256,) * 5 + (512,) * 3                            # 측정 층 여덟의 희소도 창 (run_calib COMBOS["thinkv_vote8"])
PHI = 2 * HQ * D + 2 * HKV * D + 5 * HQ                   # 희소도: 창 토큰 하나에 점수 내적 + 꺼낼 때 스케일 곱(K·V)
QUANT = 12 * HKV * D                                      # 양자화: 토큰 하나 × 층 하나, 값마다 6연산쯤(K·V). 어림
kmeans_flops = lambda nk, n: (33 * nk + 15 * n) * HKV * D  # thinkv/kmeans.py: 거리 11번(빼기·제곱·합) + 중심 갱신 10번 + 풀기


def best(f, n=7, before=lambda: None):
    ts = []
    for _ in range(n):
        before()
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return min(ts)


def bench(out):
    import numpy as np
    import torch
    import torch.nn.functional as F
    sys.path[:0] = [str(HERE), str(HERE.parents[1])]
    from ondevice.ventuno_attn import fused
    from real_buffer import BufLayer, fused_rows
    torch.manual_seed(0)
    T0 = torch.get_num_threads()
    res = {"load_avg": os.getloadavg(), "torch": torch.__version__, "torch_threads": T0, "cpus": os.cpu_count(),
           "machine": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()}
    big = torch.ones(2 ** 28, dtype=torch.float32)        # 1GiB. 읽기 속도를 재고, 캐시를 비우는 데도 쓴다
    flush = lambda: big.sum()

    # 1) 기계 한계: 메모리에서 읽는 속도
    res["read_gbs"], res["copy_gbs"] = {}, {}
    for T in sorted({1, T0}):
        torch.set_num_threads(T)
        res["read_gbs"][T] = big.numel() * 4 / best(flush) / 1e9
    for T in sorted({1, T0, os.cpu_count()}):             # 복사는 스레드마다 512MB 를 따로 (numpy 복사는 GIL 을 놓는다). 읽기 + 쓰기라 2배로 센다
        src = [np.ones(512 << 20, np.uint8) for _ in range(T)]
        dst = [np.zeros_like(s) for s in src]
        def run():
            th = [threading.Thread(target=np.copyto, args=(d, s)) for s, d in zip(src, dst)]
            [x.start() for x in th], [x.join() for x in th]
        res["copy_gbs"][T] = 2 * T * (512 << 20) / best(run) / 1e9
        del src, dst
    print("메모리 읽기 GB/초", res["read_gbs"], "복사(읽기+쓰기) GB/초", res["copy_gbs"], flush=True)

    # 2) 가중치 곱: bf16 행렬 × 벡터 (디코딩의 nn.Linear 와 같은 호출)
    res["linear"] = []
    x = torch.randn(1, 1, HID).bfloat16()
    small = torch.randn(1024, HID).bfloat16()             # 8MB: 캐시(L2 16MB)에 들어간다
    w = torch.randn(MLP, HID).bfloat16()
    many = [w.clone() for _ in range(16)]                 # 실제 MLP 층 크기 117MB × 16 = 1.9GB: 한 바퀴 돌 때마다 메모리에서 새로 읽는다
    for T in sorted({1, T0}):
        torch.set_num_threads(T)
        hot = best(lambda: [F.linear(x, small) for _ in range(100)]) / 100
        cold = best(lambda: [F.linear(x, m) for m in many], 5) / 16
        res["linear"].append(dict(threads=T, hot_gflops=2 * small.numel() / hot / 1e9, cold_gflops=2 * w.numel() / cold / 1e9,
                                  cold_read_gbs=2 * w.numel() / cold / 1e9))
        print("가중치 곱", res["linear"][-1], flush=True)
    del many, w
    # 스레드마다 캐시 안의 작은 행렬(2MB)을 따로 주고 같은 곱을 돌린 합: 메모리를 거의 읽지 않을 때 코어들이 낼 수 있는 계산 속도
    torch.set_num_threads(1)
    tiny = [torch.randn(256, HID).bfloat16() for _ in range(T0)]
    res["linear_cached_threads_gflops"] = {}
    for T in sorted({1, T0}):
        def run():
            th = [threading.Thread(target=lambda m=m: [F.linear(x, m) for _ in range(400)]) for m in tiny[:T]]
            [t.start() for t in th], [t.join() for t in th]
        res["linear_cached_threads_gflops"][T] = T * 400 * 2 * tiny[0].numel() / best(run) / 1e9
    print("가중치 곱, 캐시 안 작은 행렬을 스레드마다 따로", res["linear_cached_threads_gflops"], flush=True)
    torch.set_num_threads(T0)

    # 3) 어텐션 (C++ 융합 커널, 이 Mac 에서는 한 스레드): 압축 KV 와 무압축 KV
    f = dict(dtype=torch.bfloat16)
    q = torch.randn(HQ, D, **f)
    res["attn"] = []

    def one(kind, tokens, nbytes, flops, call):
        hot, cold = best(call, 9), best(call, 9, flush)
        res["attn"].append(dict(kind=kind, tokens=tokens, bytes=nbytes, flops=flops, hot_ms=hot * 1e3, cold_ms=cold * 1e3,
                                cold_read_gbs=nbytes / cold / 1e9, hot_gflops=flops / hot / 1e9, cold_gflops=flops / cold / 1e9))
        print("어텐션", {k: round(v, 3) if isinstance(v, float) else v for k, v in res["attn"][-1].items()}, flush=True)

    for n in (1024, 2912):                                # 프롬프트 75 + 양자화된 토큰 n (E 70%, R 20%, T 10%) + 대기 줄 20
        L = BufLayer(HKV, D, torch.bfloat16, 1 << 17, "cpu")
        L.pk, L.pv = torch.randn(HKV, 75, D, **f), torch.randn(HKV, 75, D, **f)
        t = 0
        for seg in range(n // G + 2):
            for _ in range(G if seg < n // G else 10):
                t += 1
                L.add(torch.randn(HKV, D, **f), torch.randn(HKV, D, **f), t)
                L.rt[-1] = "EEEEEEERRT"[seg % 10] if seg < n // G else "RT"[seg - n // G]
            if seg < n // G:
                L.quant("ternary" if L.rt[-1] == "T" else "nvfp4", seg, L.rt[-1])
        nbytes = (75 + L.nb) * HKV * D * 4 + sum(int(p.bt.live_mask.sum()) * (HKV * (2 * p.k.shape[2] + D // G) + 4)
                                                 + sum(c > 0 for c in p.live) * (HKV * D + 8) for p in L.pools.values())
        one("packed", len(L), nbytes, (75 + L.nb) * FULL + L.nq * PACK, lambda: fused_rows(L, q, D ** -0.5))
    for n in (1024, 3000, 10000, 30000, 100000):          # 같은 커널에 무압축(bf16)으로
        V = SimpleNamespace(pk=torch.randn(HKV, n, D).bfloat16(), pv=torch.randn(HKV, n, D).bfloat16(),
                            bk=torch.zeros(HKV, G, D, **f), bv=torch.zeros(HKV, G, D, **f), nb=0, pools={})
        one("full", n, n * HKV * D * 4, n * FULL, lambda: fused(V, q, D ** -0.5))
    res["load_avg_end"] = os.getloadavg()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print("저장", out)


def report(path, bench_path):
    rows = [json.loads(x) for x in open(path)]
    B = json.loads(Path(bench_path).read_text()) if Path(bench_path).exists() else None
    full = sorted((a["tokens"], a["cold_ms"]) for a in B["attn"] if a["kind"] == "full") if B else []
    full_ms = lambda n: min(full, key=lambda x: abs(x[0] - n))[1] / min(full, key=lambda x: abs(x[0] - n))[0] * n   # 가장 가까운 길이의 토큰당 시간 × n
    mb, gf = lambda b: f"{b / 2 ** 20:,.1f}", lambda x: f"{x / 1e9:.2f}"
    pid = lambda r: r["id"].split("/")[-1]
    out = ["| 문제 | 생성 토큰 | 정답 | 잡아 둔 KV (MB) | 그중 살아 있는 것 (MB) | 무압축 같은 길이 (MB) | 무압축 대비 | 프로세스 최대 메모리 (GB) |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {pid(r)} | {r['gen_len']:,} | {'✓' if r['correct'] else '✗'} | {mb(r['kv_bytes_alloc'])} | {mb(r['kv_bytes_live'])} | "
                   f"{mb(r['kv_bytes_fullkv_same_len'])} | {r['kv_bytes_alloc'] / r['kv_bytes_fullkv_same_len']:.1%} | "
                   # 2026-12-06 전 결과에는 실제 사용량(footprint)이 없다: rss 는 GPU 메모리와 압축된 메모리가 빠진 값이라 표시해 둔다
                   + (f"{r['footprint_peak_bytes'] / 2 ** 30:.1f} |" if r.get("footprint_peak_bytes") else f"{r['rss_peak_bytes'] / 2 ** 30:.1f} (GPU·압축분 빠짐) |"))
    sc = any("score" in r["tpot_parts_ms"] for r in rows)            # 자주 본 토큰 남기기(freq) 실행: 점수 기록 시간이 따로 있다
    multi = lambda r: r.get("attn_kernel") == "freq_attn" and r.get("attn_threads_env") != "1"   # 어텐션을 KV 헤드별로 나눠 돈 실행 (기준 측정은 한 코어)
    out += ["", "| 문제 | 토큰당 시간 평균 (ms) | 중앙값 | 90% | 99% | 최대 | 어텐션 | 희소도 재기 | 캐시 관리 |" + " 점수 기록 |" * sc
            + " 나머지(모델) | 첫 512토큰 | 끝 512토큰 | 무압축 추정(끝 길이) |", "|" + "---|" * (13 + sc)]
    for r in rows:
        t, p, c = r["tpot_ms"], r["tpot_parts_ms"], r["tpot_curve"]
        est = f"{p['rest'] + LAYERS * full_ms(r['input_len'] + r['gen_len']):.0f}{'*' * multi(r)}" if full else "-"
        out.append(f"| {pid(r)} | {t['mean']:.1f} | {t['p50']:.1f} | {t['p90']:.1f} | {t['p99']:.1f} | {t['max']:.0f} | {p['attention']:.1f}{'*' * multi(r)} | {p['measure']:.1f} | "
                   f"{p['manage']:.1f} |" + f" {p.get('score', 0):.1f} |" * sc + f" {p['rest']:.1f} | {c[0][1]:.1f} | {c[-1][1]:.1f} | {est} |")
    if any(multi(r) for r in rows):
        out += ["", "\\* 이 실행의 어텐션은 KV 헤드별로 나눠 돈 커널(freq_attn)로 잰 것이다. 무압축 추정과 아래 '읽는 속도·계산 속도'의 기준은 한 코어로 잰 값이라 서로 견주지 않는다 "
                "(같은 조건으로 보려면 KV_ATTN_THREADS=1 로 돌린 실행을 쓴다)."]
    out += ["", "| 문제 | 평균 캐시 길이 | 가중치 곱 | 어텐션 | 희소도 재기 | 대표 토큰 고르기 | 양자화 | 합 (GFLOP/토큰) | 무압축 어텐션 (평균) | 무압축 어텐션 (끝) | 무압축 합 (끝) |", "|" + "---|" * 11]
    for r in rows:
        n, P = r["gen_len"], r["input_len"]
        nbar = sum(r["band_layers"][L] * r["mean_cache_bands"][L] for L in r["band_layers"]) / LAYERS
        r["_attn"] = LAYERS * (nbar * PACK - (P + r["waiting_rows_mean"]) * (PACK - FULL))
        parts = [W_FLOPS, r["_attn"], sum(w - 8 for w in WINS) * PHI, kmeans_flops(r["kmeans"]["sum_nk"], r["kmeans"]["sum_n"]) / n, LAYERS * QUANT]
        fa, fe = LAYERS * FULL * (P + (n + 1) / 2), LAYERS * FULL * (P + n)
        out.append(f"| {pid(r)} | {nbar:,.0f} | " + " | ".join(gf(x) for x in parts) + f" | {gf(sum(parts))} | {gf(fa)} | {gf(fe)} | {gf(W_FLOPS + fe)} |")
    out += ["", "| 문제 | 단계 | 토큰당 시간 (ms) | 읽는 양 (MB) | 읽는 속도 (GB/초) | 계산 속도 (GFLOP/초) |", "|---|---|---|---|---|---|"]
    for r in rows:
        p = r["tpot_parts_ms"]
        for name, ms, nbytes, fl in (("나머지(가중치 곱)", p["rest"], W_BYTES, W_FLOPS), ("어텐션(압축 KV)", p["attention"], r["kv_bytes_live"], r["_attn"])):
            out.append(f"| {pid(r)} | {name} | {ms:.1f} | {mb(nbytes)} | {nbytes / ms / 1e6:.1f} | {fl / ms / 1e6:.1f} |")
    print("\n".join(out))
    if B:
        print(f"\n기계 한계 ({B['machine']}, torch 스레드 {B['torch_threads']}): 읽기 {B['read_gbs']} 복사 {B['copy_gbs']} GB/초")
        for a in B["linear"]:
            print("가중치 곱", {k: round(v, 1) for k, v in a.items()})
        for a in B["attn"]:
            print("어텐션", {k: round(v, 2) if isinstance(v, float) else v for k, v in a.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bench", "report"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--out", default=str(HERE / "run_mac_zero" / "bench_bound.json"))
    ap.add_argument("--bench", default=str(HERE / "run_mac_zero" / "bench_bound.json"))
    a = ap.parse_args()
    bench(a.out) if a.cmd == "bench" else report(a.path, a.bench)
