"""GPU decode 어텐션: 진짜 2·4비트로 저장된 KV를 16비트 사본으로 풀지 않고, 읽으면서 바로 계산한다.

저장 형식은 ondevice/ventuno_cache.py의 Layer·Pool과 같다(CPU용 ondevice/ventuno_attn.cpp를 GPU로 옮긴 것).
  풀 슬롯      Triton 커널. (KV 헤드, 슬롯 64개 묶음)마다 프로그램 하나가 부분 softmax(최댓값, 합, 가중합)를 낸다
  프롬프트·열린 묶음   모델 정밀도(bf16) 그대로라 PyTorch로 계산한다
두 쪽의 부분 결과를 log-sum-exp로 합친다(flash-decoding 방식). 수학적으로는 한 줄 softmax와 같고, 더하는 순서만 다르다.
"""
from functools import cache

import torch
import triton
import triton.language as tl

from ondevice.ventuno_quant import BITS, E4M3
from thinkv.quant import GRID

BLOCK_N = 64
_LUT = {  # 코드 → 격자 값 (스케일을 곱하기 전). ventuno_quant.values와 같은 표
    4: torch.cat([GRID, -GRID]),                  # nvfp4: 아래 3비트 = 크기, 넷째 비트 = 부호
    2: torch.tensor([0.0, 1.0, 0.0, -1.0]),       # ternary: 아래 비트 = 크기, 위 비트 = 부호
}


@cache
def _tables(dev, bits):
    """코드 표와 E4M3 표를 장치마다 한 번만 올린다."""
    return _LUT[bits].to(dev), E4M3.to(dev)


@triton.jit
def _pool_kernel(Q, K, V, VS, KS, GID, KG, VG, LIVE, LUT, E4, M_out, L_out, A_out, S, NBLK, scaling,
                 HKV: tl.constexpr, R: tl.constexpr, D: tl.constexpr, BITS: tl.constexpr, BLOCK: tl.constexpr):
    h = tl.program_id(0)
    blk = tl.program_id(1)
    n = blk * BLOCK + tl.arange(0, BLOCK)               # 슬롯 번호
    c = tl.arange(0, D)                                 # 채널
    r = tl.arange(0, R)                                 # KV 헤드 하나를 보는 쿼리 헤드들 (GQA)
    PER: tl.constexpr = 8 // BITS                       # 바이트 하나에 든 코드 수
    ROW: tl.constexpr = D // PER                        # 토큰 하나·헤드 하나의 바이트 수
    MASK: tl.constexpr = (1 << BITS) - 1
    ok = n < S
    live = (tl.load(LIVE + n, mask=ok, other=0) != 0) & ok
    g = tl.load(GID + n, mask=ok, other=0)              # 슬롯이 속한 묶음 번호 (키 스케일 행, glob)
    byte = c // PER
    shift = (c % PER) * BITS                            # 채널 c = 바이트 c//PER의 (c%PER)번째 코드 (ventuno_quant.pack)

    # 키: 코드 × 키 스케일(채널마다, 묶음 번호로 찾음) × glob
    kb = tl.load(K + (n[:, None] * HKV + h) * ROW + byte[None, :], mask=ok[:, None], other=0).to(tl.int32)
    kv = tl.load(LUT + ((kb >> shift[None, :]) & MASK))
    ksb = tl.load(KS + (g[:, None] * HKV + h) * D + c[None, :], mask=ok[:, None], other=0).to(tl.int32)
    kg = tl.load(KG + g, mask=ok, other=1.0)
    kf = kv * tl.maximum(tl.load(E4 + ksb) * kg[:, None], 1e-12)           # [BLOCK, D]

    q = tl.load(Q + (h * R + r[:, None]) * D + c[None, :]) * scaling        # [R, D] float32
    s = tl.sum(q[:, None, :] * kf[None, :, :], axis=2)                       # [R, BLOCK]
    s = tl.where(live[None, :], s, float("-inf"))
    m = tl.max(s, axis=1)
    p = tl.exp(s - tl.where(m == float("-inf"), 0.0, m)[:, None])          # 다 죽은 묶음이면 p = 0
    l = tl.sum(p, axis=1)

    # 값: 코드 × 값 스케일(토큰마다 채널 16개에 하나) × glob
    vb = tl.load(V + (n[:, None] * HKV + h) * ROW + byte[None, :], mask=ok[:, None], other=0).to(tl.int32)
    vv = tl.load(LUT + ((vb >> shift[None, :]) & MASK))
    vsb = tl.load(VS + (n[:, None] * HKV + h) * (D // 16) + (c // 16)[None, :], mask=ok[:, None], other=0).to(tl.int32)
    vg = tl.load(VG + g, mask=ok, other=1.0)
    vf = vv * tl.maximum(tl.load(E4 + vsb) * vg[:, None], 1e-12)           # [BLOCK, D]
    acc = tl.sum(p[:, :, None] * vf[None, :, :], axis=1)                     # [R, D]

    o = h * NBLK + blk
    tl.store(M_out + o * R + r, m)
    tl.store(L_out + o * R + r, l)
    tl.store(A_out + (o * R + r[:, None]) * D + c[None, :], acc)


def attend(L, q, scaling):
    """ventuno_cache.Layer 하나에 대한 decode 어텐션. q [Hq, D] → [Hq, D] float32. ventuno_attn.fused와 같은 자리에 쓴다."""
    hkv, P, d = L.pk.shape
    R = q.shape[0] // hkv
    dev = q.device
    qf = q.float().view(hkv, R, d).contiguous()

    # 프롬프트 + 열린 묶음 (bf16): PyTorch
    Kd = torch.cat([L.pk, L.bk[:, : L.nb]], 1).float()
    Vd = torch.cat([L.pv, L.bv[:, : L.nb]], 1).float()
    s = torch.einsum("hrd,hnd->hrn", qf * scaling, Kd)
    m = s.amax(-1)
    p = torch.exp(s - m[..., None])
    Ms, Ls, As = [m[:, None]], [p.sum(-1)[:, None]], [torch.einsum("hrn,hnd->hrd", p, Vd)[:, None]]

    # 풀 슬롯: Triton
    for pool in L.pools.values():
        S = pool.k.shape[0]
        if S == 0:
            continue
        bits = BITS[pool.kind]
        live = torch.from_numpy(pool.bt.live_mask.reshape(-1)[:S]).to(dev, non_blocking=True)
        nblk = triton.cdiv(S, BLOCK_N)
        M = torch.empty(hkv, nblk, R, device=dev)
        Lo = torch.empty(hkv, nblk, R, device=dev)
        A = torch.empty(hkv, nblk, R, d, device=dev)
        _pool_kernel[(hkv, nblk)](qf, pool.k, pool.v, pool.vs, pool.ks, pool.gid, pool.kg, pool.vg, live,
                                  *_tables(dev, bits), M, Lo, A, S, nblk, scaling,
                                  HKV=hkv, R=R, D=d, BITS=bits, BLOCK=BLOCK_N)
        Ms.append(M), Ls.append(Lo), As.append(A)

    M, Lo, A = torch.cat(Ms, 1), torch.cat(Ls, 1), torch.cat(As, 1)   # [hkv, 묶음, R(, d)]
    w = torch.exp(M - M.amax(1, keepdim=True))                        # 프롬프트가 늘 있어 최댓값은 유한하다
    out = (w[..., None] * A).sum(1) / (w * Lo).sum(1)[..., None]
    return out.reshape(hkv * R, d)
