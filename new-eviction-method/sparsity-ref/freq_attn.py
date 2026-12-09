"""'어느 토큰을 봤는지'까지 내는 C++ 융합 어텐션(freq_attn.cpp)을 ctypes 로 부른다 (2026-12-06).

ondevice/ventuno_attn.py 와 같은 방식이다: 처음 불릴 때 컴파일해 임시 폴더에 .so 를 만들고, 소스나 옵션이 바뀌면 다시 만든다.
  freq_rows(L, q, scaling, elig)  → (어텐션 출력 [Hq, D] float32, 행 [n])   real_buffer.fused_rows 와 같은 출력 + 행
  torch_row(L, q, scaling, elig)  → 행 [n]   같은 행을 풀어서 PyTorch 로 (검사용, C++ 커널이 없는 곳)
행: KV 헤드마다 (쿼리 헤드 4개의 최댓값 → elig 가 True 인 칸끼리 softmax) → KV 헤드 평균. 희소도 함수(real_buffer.phi)와 같은 순서이고 창만 캐시 전체다.
열 순서: 프롬프트 → 대기 줄 → 풀 슬롯(BITS 순서: nvfp4, ternary). 풀 슬롯이 시작하는 열 = 프롬프트 길이 + 대기 줄 길이.
"""
import ctypes
import hashlib
import os
import subprocess
import tempfile
from functools import cache

import torch

from ondevice.ventuno_attn import CPool, i32, i64, ptr
from ondevice.ventuno_quant import BITS, E4M3

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "freq_attn.cpp")


@cache
def _lib():
    flags = ["-O3", "-std=c++17", "-shared", "-fPIC"] + os.environ.get("VENTUNO_CXXFLAGS", "").split()
    key = hashlib.sha1(open(SRC, "rb").read() + " ".join(flags).encode()).hexdigest()[:12]
    so = os.path.join(tempfile.gettempdir(), f"freq_attn_{key}.so")
    if not os.path.exists(so):
        tmp = f"{so}.{os.getpid()}"                 # 두 프로세스가 같이 시작해도 반쯤 쓴 파일을 읽지 않게 따로 만들어 이름만 바꾼다
        cmd = [os.environ.get("CXX", "c++"), *flags, SRC, "-o", tmp]
        if subprocess.run(cmd + ["-fopenmp"], capture_output=True).returncode:      # Mac 기본 clang 은 OpenMP 가 없다 (커널이 GCD 로 나눠 돈다)
            subprocess.run(cmd, check=True)
        os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    for f in (lib.freq_attend_bf16, lib.freq_attend_f32):
        f.argtypes = [ptr, i32, i32, i32, ctypes.c_float, ptr, ptr, i64, ptr, ptr, i64, ptr, i32, ptr, ptr, ptr, ptr]
        f.restype = None
    return lib


def freq_rows(L, q, scaling, elig=None):
    """real_buffer.BufLayer 하나에 대한 decode 어텐션. q [Hq, D] → (출력 [Hq, D] float32, 행 [n] float32).
    elig [n] bool: 행에 넣을 칸. None 이면 행을 내지 않는다 (출력만, 행 자리에 None).
    커널은 대기 줄이 16줄이라고 보고 읽으므로(여기는 최대 47줄), fused_rows 처럼 대기 줄을 프롬프트 뒤에 붙여 넘긴다."""
    pk, pv = torch.cat([L.pk, L.bk[:, :L.nb]], 1), torch.cat([L.pv, L.bv[:, :L.nb]], 1)
    hkv, P, d = pk.shape
    assert d % 64 == 0, "unpack이 16바이트씩 읽는다"
    lib = _lib()
    fn = {torch.bfloat16: lib.freq_attend_bf16, torch.float32: lib.freq_attend_f32}[pk.dtype]
    ps = list(L.pools.values())
    cp = (CPool * len(ps))(*[CPool(p.k.data_ptr(), p.v.data_ptr(), p.vs.data_ptr(), p.ks.data_ptr(),
                                   p.bt.live_mask.ctypes.data, p.gid.data_ptr(), p.kg.data_ptr(), p.vg.data_ptr(),
                                   p.k.shape[0], p.ks.shape[0], BITS[p.kind]) for p in ps])
    q = q.float().contiguous()
    out = torch.empty_like(q)
    row = el = None
    if elig is not None:
        n = P + sum(p.k.shape[0] for p in ps)
        assert elig.shape == (n,), (elig.shape, n)
        el, row = elig.to(torch.uint8).contiguous(), torch.empty(n)
    fn(q.data_ptr(), q.shape[0], hkv, d, scaling, pk.data_ptr(), pv.data_ptr(), P, L.bk.data_ptr(), L.bv.data_ptr(), 0,
       cp, len(ps), E4M3.data_ptr(), out.data_ptr(), el.data_ptr() if el is not None else None, row.data_ptr() if row is not None else None)
    return out, row


def torch_row(L, q, scaling, elig):
    """freq_rows 의 행을 풀어서 PyTorch 로 계산한다. 열 순서가 같다. 죽은 슬롯·빈 슬롯도 풀지만 elig 가 False 라 0 이 된다."""
    parts = [L.pk.float(), L.bk[:, :L.nb].float()]
    for p in L.pools.values():
        if p.k.shape[0]:
            parts.append(p.dense(list(range(p.k.shape[0])), torch.float32)[0])
    K = torch.cat(parts, 1)                                                         # [Hkv, n, D]
    s = (q.float().view(K.shape[0], q.shape[0] // K.shape[0], -1) @ K.transpose(-1, -2)) * scaling
    return torch.softmax(s.amax(1).masked_fill(~elig, float("-inf")), -1).nan_to_num(0.0).mean(0)   # elig 가 하나도 없으면 0
