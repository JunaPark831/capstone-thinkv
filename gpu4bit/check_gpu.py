"""GPU 서버에서 돌리는 검사 네 가지. 리포 맨 위(/workspace)에서:  python -m gpu4bit.check_gpu

1. 커널: 무작위 KV를 진짜 2·4비트로 저장하고 일부를 퇴출한 뒤, Triton 결과를 '전부 풀어서 PyTorch로 계산한 값'과 비교한다
2. 생성: 8B로 300토큰을 탐욕 생성. 같은 엔진에서 어텐션만 Triton / PyTorch로 바꿔 토큰이 얼마나 같은지 본다
3. 메모리: 엔진이 실제로 잡은 바이트와, 같은 길이를 무압축으로 갖고 있을 때의 바이트
4. 속도: 같은 2,000토큰 생성에서 무압축(HF 기본)과 진짜 4비트 엔진의 초당 토큰
"""
import time

import torch

import thinkv.press  # noqa: F401  eager_sparsity 어텐션 등록
from gpu4bit.real4 import Real4
from gpu4bit.triton_attn import attend
from kernels.block_table import E, R, T
from ondevice.measure_scale_waste import MODEL, aime_prompt
from ondevice.ventuno_cache import Engine, Layer, attach, eager
from ondevice.ventuno_quant import G

dev = "cuda"


def check_kernel():
    torch.manual_seed(0)
    hkv, d, hq = 8, 128, 32
    L = Layer(hkv, d, torch.bfloat16, 4096, dev)
    L.pk = torch.randn(hkv, 100, d, device=dev, dtype=torch.bfloat16)
    L.pv = torch.randn(hkv, 100, d, device=dev, dtype=torch.bfloat16)
    for seg, (kind, ttype) in enumerate([("nvfp4", R), ("ternary", T), ("nvfp4", E), ("nvfp4", R), ("ternary", T)] * 4):
        for _ in range(128 // G):                       # 구간 하나 = 128토큰 = 묶음 8개
            L.bk.normal_(), L.bv.normal_()
            L.quant(kind, seg, ttype)
    for seg, new in [(0, 4), (1, 8), (2, 32), (5, 64), (7, 4)]:   # 퇴출로 빈칸을 만든다
        L.evict(seg, new)
    L.bk.normal_(), L.bv.normal_()
    L.nb = 5
    worst = 0.0
    for _ in range(5):
        q = torch.randn(hq, d, device=dev, dtype=torch.bfloat16)
        K, V = L.dense(torch.float32)
        ref = eager(q.float(), K, V, d ** -0.5)
        out = attend(L, q, d ** -0.5)
        worst = max(worst, ((out - ref).abs().max() / ref.abs().max()).item())
    print(f"[1 커널] 살아 있는 토큰 {len(L)}개, Triton 대 PyTorch 최대 상대 오차 {worst:.2e}", "통과" if worst < 1e-4 else "실패")


def greedy(model, ids, tok, n, eng=None):
    kw = {}
    if eng is not None:
        attach(model, eng)
        kw["past_key_values"] = Real4(n).make_cache()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id, **kw)
    torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    model.set_attn_implementation("eager_sparsity")
    return out[0, ids.shape[1]:], sec


def main():
    check_kernel()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=dev,
                                                 attn_implementation="eager_sparsity").eval()
    ids = aime_prompt(tok).to(dev)
    short = dict(tau=16, retain=(8, 4), budget=256, labels="periodic")   # 300토큰 안에 퇴출이 여러 번 일어나게

    a, _ = greedy(model, ids, tok, 300, Engine.from_config(model.config, torch.bfloat16, 300, attn="triton", device=dev, **short))
    b, _ = greedy(model, ids, tok, 300, Engine.from_config(model.config, torch.bfloat16, 300, attn="torch", device=dev, **short))
    same = (a == b).int()
    first = int((same == 0).nonzero()[0]) if (same == 0).any() else len(same)
    print(f"[2 생성] 300토큰 중 Triton·PyTorch가 같은 토큰 {int(same.sum())}개, 처음 갈라진 위치 {first}",
          "(더하는 순서만 달라 bf16 반올림으로 갈라질 수 있다. 앞쪽 100토큰 이상 같으면 정상으로 본다)")

    n = 2000                                            # 주기 라벨은 1,280토큰에서 첫 전환 구간이 닫혀 퇴출이 한 번 일어난다
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    _, sec_full = greedy(model, ids, tok, n)
    peak_full = torch.cuda.max_memory_allocated() - base
    torch.cuda.reset_peak_memory_stats()
    press = Real4(n, budget=3000, labels="periodic")
    with press(model):
        _, sec_real = greedy(model, ids, tok, n, press.engine)
    peak_real = torch.cuda.max_memory_allocated() - base
    s = press.stats()
    mib = 2 ** 20
    print(f"[3 메모리] {n}토큰 뒤 KV: 진짜 저장 {s['kv_bytes_live'] / mib:.1f}MiB (잡아 둔 것 {s['kv_bytes_alloc'] / mib:.1f}MiB), "
          f"같은 길이 무압축 {s['kv_bytes_fullkv_same_len'] / mib:.1f}MiB → {100 * s['kv_bytes_live'] / s['kv_bytes_fullkv_same_len']:.1f}%")
    print(f"          생성 중 GPU 메모리 증가분 최댓값: 무압축 {peak_full / mib:.0f}MiB, 진짜 4비트 {peak_real / mib:.0f}MiB (활성값·임시 텐서 포함)")
    print(f"[4 속도] {n}토큰: 무압축 {n / sec_full:.1f} tok/s, 진짜 4비트 {n / sec_real:.1f} tok/s")


if __name__ == "__main__":
    main()
