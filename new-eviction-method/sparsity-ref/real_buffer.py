"""스텝마다 라벨 + 유형별 버퍼(run_calib.BufferPress)를 진짜 2·4비트 저장 위에서 돌린다 (2026-12-05 사용자 지시).

저장소(ondevice.ventuno_cache.Pool)·Triton 어텐션(gpu4bit.triton_attn)·HF 연결(attach, CountLayer)은 있는 것을 그대로 쓴다.
여기에는 버퍼 방식에만 필요한 것만 둔다:
  BufLayer   대기 줄에 유형이 섞여 있다 (유형마다 16개가 모이면 그 16개만 풀에 넣는다). 슬롯마다 들어온 스텝을 적어 둔다
  BufEngine  층 묶음마다 따로 세운 계획(BufferPress.plan_band 를 그대로 부른다)과 여러 측정 층의 희소도
  RealBuffer run_e4 가 press 자리에 넣는 것 (gpu4bit.Real4 와 같은 모양)
어텐션은 세 가지: GPU 는 Triton, CPU 는 C++ 융합 커널(ondevice.ventuno_attn, 둘 다 2·4비트 값을 읽으면서 바로 계산),
"torch" 는 풀어서 PyTorch (가짜 양자화 BufferPress 와 토큰까지 같은지 보는 검사용).

freq (2026-12-06 사용자 결정): 구간을 줄일 때 K-평균 대신 '자주 본 토큰'을 남긴다. 층마다 자기 어텐션만 본다.
  봤다    그 스텝·그 층의 행(freq_attn 참고: 희소도와 같은 정의, 창만 캐시 전체)에서 최댓값의 1% 이상인 칸
  S, E    슬롯마다. 스텝마다 셀 수 있는 칸이면 E += 1, 봤으면 S += 1. 그 층 묶음에서 T 구간이 닫히면(생각 전환) 둘 다 × fade(0.8)
  점수    norm="rate": (S + 1) / (E + 1) = 최근에 가중치를 둔 '본 비율' (갓 들어온 토큰은 1). norm="count": S 그대로
  남기기  점수가 높은 것부터, 같으면 나중에 들어온 것 (BufLayer.pick_freq)

묶어서 고르기 (2026-12-06 오후 사용자 지시: "두가지 방법 모두 해보자"). 점수·줄이는 단계·남기는 수는 freq 와 같고, 구간 안에서 누구를 남길지만 다르다.
  group="chunk4"  이웃 조각: 구간에 들어온 순서로 4개씩 한 조각(구간이 닫힐 때 32조각, 끝까지 그대로). 조각 점수(남은 토큰 점수의 합)가
                  높은 조각부터 통째로 남기고, 수를 맞추는 경계 조각만 일부 남긴다 (order_chunk). K-평균은 쓰지 않는다
  group="clus32"  닮은 무리: 구간을 처음 줄일 때 K-평균으로 한 번만 묶고(무리 수 = 토큰 수 ÷ 4, 128이면 32) 끝까지 쓴다.
                  무리마다 점수 높은 토큰부터 남긴다: 모든 무리의 1등, 그다음 2등 … (order_clus)
"""
import hashlib
import os
import resource
import sys
from contextlib import contextmanager
from time import perf_counter, strftime
from types import SimpleNamespace

import torch

from gpu4bit.real4 import Real4
from ondevice.ventuno_cache import TYPE, Pool, _grow, attach, eager
from ondevice.ventuno_quant import BITS, G
from thinkv.kmeans import select_representative_tokens

CAP = 3 * G      # 대기 줄 최대 47줄: 유형 셋 × 15 + 방금 16번째가 된 토큰 + 라벨 전인 이번 토큰
GROUP = 4        # 묶음 하나의 토큰 수 (group="chunk4": 들어온 순서로 4개씩, group="clus32": 무리 수 = 구간 토큰 수 ÷ 4)


def kmeans_assign(keys, K, iters=10):
    """thinkv.kmeans.select_representative_tokens 와 같은 묶기(처음 중심·반복 횟수가 같다)에서 토큰마다 무리 번호만 낸다. keys [Hkv, n, D] → [n]."""
    n = keys.shape[1]
    x = keys.permute(1, 0, 2).reshape(n, -1).float()
    cen = x[torch.linspace(0, n - 1, K, device=x.device).round().long()]
    for _ in range(iters):
        a = torch.cdist(x, cen).argmin(1)
        cnt = torch.bincount(a, minlength=K)
        cen = torch.where(cnt[:, None] > 0, torch.zeros_like(cen).index_add_(0, a, x) / cnt.clamp_min(1)[:, None], cen)   # 빈 무리는 중심 유지
    return torch.cdist(x, cen).argmin(1)


def _members(grp):
    mem = {}
    for j, g in enumerate(grp):
        mem.setdefault(g, []).append(j)
    return list(mem.values())


def order_chunk(sc, born, grp):
    """이웃 조각을 통째로. 남길 순서대로 자리 번호를 돌려준다 (앞에서 new 개가 남는다).
    조각 점수 = 남아 있는 토큰 점수의 합 (그래서 이미 일부가 빠진 조각이 다음에 먼저 빠진다), 같으면 나중에 들어온 조각.
    조각 안에서는 점수 높은 것부터라, new 개째가 걸리는 경계 조각만 일부가 남는다."""
    key = lambda j: (-sc[j], -born[j])
    chunks = sorted(_members(grp), key=lambda m: (-sum(sc[j] for j in m), -max(born[j] for j in m)))
    return [j for m in chunks for j in sorted(m, key=key)]


def order_clus(sc, born, grp):
    """닮은 무리마다 점수 높은 토큰부터. 모든 무리의 1등이 먼저, 그다음 2등 … 같은 등수 안에서는 점수 높은 것, 같으면 나중에 들어온 것.
    그래서 new 가 무리 수 이상이면 모든 무리가 하나 이상 남고, 그보다 적으면 1등의 점수가 높은 무리만 남는다."""
    key = lambda j: (-sc[j], -born[j])
    rank = {j: r for m in _members(grp) for r, j in enumerate(sorted(m, key=key))}
    return sorted(range(len(sc)), key=lambda j: (rank[j], *key(j)))


class BufLayer:
    """층 하나의 KV: 프롬프트 + 대기 줄 + 풀 두 개. ondevice 의 Layer 와 같은 이름(pk·bk·nb·pools)이라 Triton 어텐션과 Real4.stats 가 그대로 읽는다."""

    def __init__(self, hkv, d, dtype, max_tokens, device, freq=None):
        f = dict(dtype=dtype, device=device)
        self.pk, self.pv = torch.empty(hkv, 0, d, **f), torch.empty(hkv, 0, d, **f)
        self.bk, self.bv = torch.zeros(hkv, CAP, d, **f), torch.zeros(hkv, CAP, d, **f)
        self.fq = freq                               # None 이면 K-평균. dict(norm=, fade=) 이면 자주 본 토큰 남기기
        self.S = {kind: torch.zeros(0, device=device) for kind in BITS}      # 슬롯마다 '봤다' 흔적 (freq 일 때만 쓴다)
        self.E = {kind: torch.zeros(0, device=device) for kind in BITS}      # 슬롯마다 셀 수 있었던 스텝 수 (S 와 같이 흐려진다)
        self.el, self.pel = {}, None                 # 이번 스텝에 셀 수 있는 칸: 풀마다, 프롬프트
        self.sel = [0, 0, 0, 0.0, 0.0, 0.0, 0]       # 고르기 기록: 횟수, 후보 토큰 수, 버린 수, 버린 토큰의 나이 순위 합, 남긴 점수 합, 버린 점수 합, 경계에서 동점이던 횟수
        self.tot = {kind: [0, 0] for kind in BITS}   # 풀마다 [셀 수 있었던 슬롯·스텝 수, 그중 '봤다'] (흐려지지 않는 누적. 압축된 캐시에서 '봤다'가 얼마나 켜지는지 보려고)
        self.sel_s = 0.0                             # 남길 토큰을 고르는 데 쓴 시간 (초, K-평균이든 점수든)
        self.nb, self.rt, self.rtm = 0, [], []       # 대기 줄: 토큰 수, 줄마다 유형(라벨 전이면 None), 줄마다 들어온 스텝
        self.pools = {kind: Pool(kind, hkv, d, max_tokens, device) for kind in BITS}
        self.born = {kind: torch.empty(0, dtype=torch.int32, device=device) for kind in BITS}   # 슬롯마다 들어온 스텝
        self.grp = {kind: torch.empty(0, dtype=torch.int16, device=device) for kind in BITS}    # 슬롯마다 묶음 번호 (freq 의 group 일 때만. 닮은 무리는 정하기 전 -1)
        self.segs = {}                             # 구간 번호 -> (풀 이름, [장부의 Segment, ...]). 버퍼 셋이 번갈아 차서 장부 구간이 여러 조각이 된다
        self.nq = 0                                  # 풀에 살아 있는 토큰 수
        self.km = [0, 0, 0]

    def __len__(self):
        return self.pk.shape[1] + self.nq + self.nb

    def add(self, k, v, t):
        self.bk[:, self.nb], self.bv[:, self.nb] = k, v
        self.rt.append(None)
        self.rtm.append(t)
        self.nb += 1

    def assign(self, x):
        assert self.rt[-2] is None
        self.rt[-2] = x                              # 직전 스텝 토큰은 끝에서 둘째 줄

    def quant(self, kind, seg, x):
        """대기 줄에서 유형 x 인 16줄을 풀에 넣고 줄을 당긴다."""
        dev = self.bk.device
        idx = [i for i, y in enumerate(self.rt) if y == x]
        keep = [i for i, y in enumerate(self.rt) if y != x]
        assert len(idx) == G
        pool, ii = self.pools[kind], torch.tensor(idx, device=dev)
        pool.put(seg, TYPE[x], self.bk[:, ii], self.bv[:, ii])
        piece = pool.bt.seqs[0].segments[-1]         # 방금 쓴 16개가 들어간 장부 구간
        parts = self.segs.setdefault(seg, (kind, []))[1]
        if not parts or parts[-1] is not piece:
            parts.append(piece)
        self.born[kind] = _grow(self.born[kind], pool.k.shape[0], pool.cap)
        new = torch.tensor(piece.slots[-G:], device=dev)
        self.born[kind][new] = torch.tensor([self.rtm[i] for i in idx], dtype=torch.int32, device=dev)
        if self.fq:                                  # 슬롯을 다시 쓰는 경우가 있어 들어올 때마다 0 으로
            for a in (self.S, self.E):
                a[kind] = _grow(a[kind], pool.k.shape[0], pool.cap)
                a[kind][new] = 0
            if self.fq.get("group"):                 # 이웃 조각: 이 구간에 들어온 순서 ÷ 4 (구간은 닫히기 전에는 줄지 않는다). 닮은 무리: 처음 줄일 때 정한다
                self.grp[kind] = _grow(self.grp[kind], pool.k.shape[0], pool.cap)
                base = sum(len(p.slots) for p in parts) - G
                self.grp[kind][new] = (torch.arange(base, base + G, device=dev) // GROUP).to(torch.int16) if self.fq["group"] == "chunk4" else -1
        kk =torch.tensor(keep, dtype=torch.long, device=dev)
        self.bk[:, :len(keep)], self.bv[:, :len(keep)] = self.bk[:, kk], self.bv[:, kk]
        self.rt, self.rtm, self.nb = [self.rt[i] for i in keep], [self.rtm[i] for i in keep], len(keep)
        self.nq += G

    def evict(self, seg, new):
        """구간 seg 를 new 개로 줄인다. 남길 토큰은 그 구간의 (풀어 낸) 키로 K-평균을 돌려 고른다 (들어온 순서로 넣는다). freq 면 자주 본 토큰 (pick_freq)."""
        kind, parts = self.segs[seg]
        pool, slots = self.pools[kind], [x for p in parts for x in p.slots]
        t0 = perf_counter()
        if not new:                                  # 0 이면 통째로 뺀다
            keep = set()
        elif self.fq:
            keep = self.pick_freq(kind, slots, new, pool)
        else:
            keep = set(select_representative_tokens(pool.dense(slots, self.pk.dtype)[0], new).tolist())
        self.sel_s += perf_counter() - t0
        if 0 < new < len(slots) and not self.fq:     # K-평균이 실제로 돈 경우만 센다 (연산량 계산용): 횟수, 토큰 수 합, 토큰 수 × 군집 수 합
            self.km = [self.km[0] + 1, self.km[1] + len(slots), self.km[2] + len(slots) * new]
        pool.evict([x for j, x in enumerate(slots) if j not in keep])
        self.nq -= len(slots) - len(keep)

    def score(self, kind, ii):
        """슬롯 ii 의 점수. rate: 최근에 가중치를 둔 '본 비율' (S + 1) / (E + 1), count: 흐려진 횟수 S 그대로."""
        S, E = self.S[kind][ii], self.E[kind][ii]
        return (S + 1) / (E + 1) if self.fq["norm"] == "rate" else S

    def pick_freq(self, kind, slots, new, pool=None):
        """자주 본 토큰 new 개를 남긴다: 점수가 높은 것부터, 같으면 나중에 들어온 것. slots 안에서의 자리 번호 집합을 돌려준다 (K-평균 쪽과 같은 모양).
        group 이 있으면 묶음 단위로 고른다 (머리말의 '묶어서 고르기')."""
        ii = torch.tensor(slots, device=self.bk.device)
        sc, born = self.score(kind, ii).tolist(), self.born[kind][ii].tolist()
        group = self.fq.get("group")
        if group == "clus32" and (self.grp[kind][ii] < 0).any():     # 이 구간을 처음 줄인다: 닮은 것끼리 한 번 묶어 끝까지 쓴다
            K = max(len(slots) // GROUP, 1)
            self.grp[kind][ii] = kmeans_assign(pool.dense(slots, self.pk.dtype)[0], K).to(torch.int16)
            self.km = [self.km[0] + 1, self.km[1] + len(slots), self.km[2] + len(slots) * K]
        if group:
            order = (order_chunk if group == "chunk4" else order_clus)(sc, born, self.grp[kind][ii].tolist())
        else:
            order = sorted(range(len(slots)), key=lambda j: (-sc[j], -born[j]))
        if new < len(slots):                         # 기록: 버린 토큰이 구간 안에서 얼마나 새것이었나 (0 = 가장 오래된 … 1 = 가장 새것. 0.5 면 나이와 무관)
            rank = {j: r for r, j in enumerate(sorted(range(len(slots)), key=lambda j: born[j]))}
            drop, st = order[new:], self.sel
            st[0], st[1], st[2] = st[0] + 1, st[1] + len(slots), st[2] + len(drop)
            st[3] += sum(rank[j] for j in drop) / max(len(slots) - 1, 1)
            st[4], st[5] = st[4] + sum(sc[j] for j in order[:new]), st[5] + sum(sc[j] for j in drop)
            st[6] += sc[order[new - 1]] == sc[order[new]]      # 남긴 것 중 꼴찌와 버린 것 중 첫째의 점수가 같다: 이 고르기는 '나중에 들어온 것' 규칙이 갈랐다
        return set(order[:new])

    def elig(self, t):
        """이번 스텝(t)에 '봤는지'를 셀 수 있는 칸 [n] bool. 열 순서는 freq_attn 과 같다 (프롬프트 → 대기 줄 → 풀 슬롯).
        희소도 함수(phi)처럼 프롬프트 앞 4칸과 가장 최근 8개(이번 토큰 포함)는 뺀다. 죽은 슬롯·빈 슬롯도 뺀다."""
        dev = self.bk.device
        if self.pel is None:
            self.pel = torch.arange(self.pk.shape[1], device=dev) >= 4
        parts = [self.pel, torch.tensor(self.rtm, device=dev) <= t - 8]
        for kind, pool in self.pools.items():
            S = pool.k.shape[0]
            live = torch.from_numpy(pool.bt.live_mask.reshape(-1)[:S]).to(dev)
            self.el[kind] = (live != 0) & (self.born[kind][:S] <= t - 8)
            parts.append(self.el[kind])
        return torch.cat(parts)

    def see(self, row):
        """이번 스텝의 행 [n] 으로 풀 슬롯의 S·E 를 올린다. 방금 elig(t) 로 만든 칸(self.el)을 쓴다. 봤다 = 행 최댓값의 1% 이상."""
        off, thr = self.pk.shape[1] + self.nb, 0.01 * row.max()
        for kind, pool in self.pools.items():
            S = pool.k.shape[0]
            if S:
                el = self.el[kind]
                seen = (row[off:off + S] >= thr) & el
                self.E[kind][:S] += el
                self.S[kind][:S] += seen
                n = self.tot[kind]
                n[0], n[1] = n[0] + int(el.sum()), n[1] + int(seen.sum())
            off += S

    def fade(self, f):
        """생각 전환(이 층 묶음의 T 구간이 닫힘): 흔적을 흐리게 한다."""
        for a in (self.S, self.E):
            for x in a.values():
                x *= f

    def tail(self, m, dtype=None):
        """가장 최근에 들어온 생성 토큰 m 개의 K, V [Hkv, m, D] 를 들어온 순서로. 풀에 있는 것은 풀어서 낸다."""
        dtype, dev, off = dtype or self.pk.dtype, self.bk.device, self.nb
        tm = [torch.tensor(self.rtm, dtype=torch.int32, device=dev)]
        for kind, pool in self.pools.items():
            S = pool.k.shape[0]
            live = torch.from_numpy(pool.bt.live_mask.reshape(-1)[:S]).to(dev)
            tm.append(torch.where(live.bool(), self.born[kind][:S], -1))
        top = torch.cat(tm).topk(m).indices.flip(0)  # 들어온 스텝이 큰 m 개를 작은 것부터
        K = torch.empty(self.pk.shape[0], m, self.pk.shape[2], dtype=dtype, device=dev)
        V = torch.empty_like(K)
        sel = top < off
        K[:, sel], V[:, sel] = self.bk[:, top[sel]].to(dtype), self.bv[:, top[sel]].to(dtype)
        for kind, pool in self.pools.items():
            S = pool.k.shape[0]
            sel = (top >= off) & (top < off + S)
            if S and sel.any():
                K[:, sel], V[:, sel] = pool.dense((top[sel] - off).tolist(), dtype)
            off += S
        return K, V


def phi(q, L, scaling, ref, win):
    """run_calib 의 희소도(FN[ref, win])와 같은 값. 캐시 위치 max(4, g-win+1) … g-8 의 키만 꺼내 계산한다 (g = 이번 토큰의 위치).
    q [Hq, D]. 창이 16칸 미만이면 NaN (256칸 최댓값만 원본 thinkv.press 처럼 1칸 미만일 때)."""
    P, g = L.pk.shape[1], len(L) - 1
    lo, hi = max(4, g - (win - 1)), g - 8
    if hi - lo + 1 < (1 if (ref, win) == ("max", 256) else 16):
        return torch.full((), float("nan"), device=q.device)
    m = g - max(lo, P) + 1                           # 위치 max(lo, P) … g 의 생성 토큰 수. 그 가운데 마지막 8개는 창 밖
    parts = [L.pk[:, lo:min(hi, P - 1) + 1]] if lo < P else []
    if m > 8:
        parts.append(L.tail(m)[0][:, :m - 8])
    k = torch.cat(parts, 1)
    s = (q.view(k.shape[0], q.shape[0] // k.shape[0], -1) @ k.transpose(-1, -2)) * scaling
    row = s.float().amax(1).softmax(-1).mean(0)
    return (row < 0.01 * (row.topk(5).values.mean() if ref == "top5" else row.amax())).float().mean()


def fused_rows(L, q, scaling):
    """C++ 융합 커널. 커널은 대기 줄이 16줄이라고 보고 읽으므로(여기는 최대 47줄), 대기 줄을 프롬프트 뒤에 붙여 넘긴다 (둘 다 모델 정밀도라 계산은 같다)."""
    from ondevice.ventuno_attn import fused
    return fused(SimpleNamespace(pk=torch.cat([L.pk, L.bk[:, :L.nb]], 1), pv=torch.cat([L.pv, L.bv[:, :L.nb]], 1),
                                 bk=L.bk, bv=L.bv, nb=0, pools=L.pools), q, scaling)


class BufEngine:
    """층마다 KV 저장 + 퇴출 + decode 어텐션. 계획·라벨은 press(BufferPress)가 갖고, 여기서는 같은 순서로 부르기만 한다."""

    def __init__(self, cfg, dtype, max_tokens, press, fns, classify, attn, device, freq=None):
        d = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.layers = [BufLayer(cfg.num_key_value_heads, d, dtype, max_tokens, device, freq) for _ in range(cfg.num_hidden_layers)]
        self.p, self.fns, self.classify, self.attn = press, fns, classify, attn     # fns: 측정 층 -> (기준, 창)
        self.fq = freq                               # 자주 본 토큰 남기기 (BufLayer 설명). None 이면 K-평균
        self.dev = torch.device(device)              # KV 를 두는 곳. Mac 은 모델이 GPU(mps), KV·어텐션은 CPU
        self.t, self.phi, self.cur = 0, {L: {} for L in fns}, {}     # phi: 측정 층 -> {스텝: 희소도}. 라벨은 직전·이번 스텝 값만 읽으므로 그 둘만 둔다
        self.rows = [0, 0, 0]                        # 대기 줄 길이: 합, 센 횟수, 최대 (층·스텝마다)
        self.clock = []                              # 스텝마다 [시작 시각, 어텐션, 희소도 재기, 캐시 관리(넣기·라벨·양자화·퇴출)] 초. freq 면 끝에 [점수 기록] 하나 더
        # GPU 에서 시각을 제대로 재려면 GPU 가 밀린 일을 끝내기를 기다려야 한다. 기본은 스텝 시작에서만 기다린다(토큰당 시간은 맞고, 층 안의 몫은 못 믿는다).
        # 층 안의 몫까지 재려면 KV_SYNC=layer: 층마다 다섯 번(토큰당 160번, freq 면 일곱 번) 기다리므로 GPU 를 혼자 쓸 때만 켠다 (여러 프로세스가 나눠 쓰면 기다릴 때마다 차례를 넘겨 크게 느려진다)
        cuda = torch.device(device).type == "cuda"
        wait = lambda: (torch.cuda.synchronize(), perf_counter())[1]
        self.sync = os.environ.get("KV_SYNC", "step") if cuda else "cpu"
        self.now = wait if self.sync == "layer" else perf_counter
        self.step_now = wait if cuda else perf_counter

    def prefill(self, l, k, v):
        L = self.layers[l]
        assert L.pk.shape[1] == 0, "프롬프트는 한 번에 온다고 본다"
        L.pk, L.pv = k.to(self.dev).clone(), v.to(self.dev).clone()
        if l == 0:
            self.p.start(len(self.layers), k.shape[1])
            self.first = {b: self.p.band.index(b) for b in self.p.st}

    def attend(self, l, q, k, v, scaling):
        """decode 토큰 하나. q [Hq, D], k·v [Hkv, D] → 어텐션 출력 [Hq, D]. 순서는 BufferPress.forward_hook 과 같다."""
        L, p = self.layers[l], self.p
        mdev = q.device                              # 모델이 다른 장치(Mac GPU)에 있으면 이번 토큰의 q·k·v 만 CPU 로 가져오고 출력만 돌려보낸다 (메모리를 같이 써 싸다)
        if mdev != self.dev:
            q, k, v = q.to(self.dev), k.to(self.dev), v.to(self.dev)
        t0 = (self.step_now if l == 0 else self.now)()
        if l == 0:
            self.t += 1
            self.clock.append([t0, 0.0, 0.0, 0.0] + [0.0] * bool(self.fq))
            if len(self.clock) % 512 == 1 and self.t > 1:                    # 로그에 진행 한 줄 (끝나기 전에는 몇 토큰째인지 밖에서 볼 길이 없다)
                print(progress(self.clock, p.log["cache_len"][-1]), flush=True)
        t = self.t
        L.add(k, v, t)
        t1 = self.now()
        el = L.elig(t) if self.fq else None          # 이번 스텝에 '봤는지'를 셀 칸
        te, row = (self.now() if self.fq else t1), None       # K-평균이면 시각을 더 읽지 않는다 (GPU 에서 KV_SYNC=layer 면 읽을 때마다 기다린다)
        if self.attn == "torch":
            K, V = L.tail(L.nq + L.nb)
            out = eager(q, torch.cat([L.pk, K], 1), torch.cat([L.pv, V], 1), scaling)
        elif self.attn == "fused" and self.fq:       # 어텐션을 계산하면서 행도 같이 낸다 (freq_attn.cpp). 출력은 fused_rows 와 비트까지 같다
            from freq_attn import freq_rows
            out, row = freq_rows(L, q, scaling, el)
            out = out.to(q.dtype)
        elif self.attn == "fused":
            out = fused_rows(L, q, scaling).to(q.dtype)
        else:
            from gpu4bit.triton_attn import attend as triton_attend
            out = triton_attend(L, q, scaling).to(q.dtype)
        t2 = self.now()
        if self.fq:
            if row is None:                          # C++ 커널이 아닌 길(검사용 torch, GPU): 풀어서 따로 계산한다 (느리다)
                from freq_attn import torch_row
                row = torch_row(L, q, scaling, el)
            L.see(row)
        ts = self.now() if self.fq else t2
        if l in self.fns:
            self.phi[l][t] = phi(q, L, scaling, *self.fns[l])
            self.phi[l].pop(t - 2, None)             # 지난 값은 버린다 (생성 내내 쌓으면 측정 층 8개에 토큰당 3KB 가 남는다)
        t3 = self.now()
        b = p.band[l]
        s = p.st[b]
        if l == 0 and t > 1:                         # 직전 스텝 토큰의 라벨 (그 스텝의 희소도)
            v8 = torch.stack([self.phi[M][t - 1] for M in p.spec]).tolist()
            self.cur = {M: self.classify(x, p.spec[M]) for M, x in zip(p.spec, v8)}
        if l == self.first[b]:
            if b < 0 and t > 1:                      # 31번 층: BufferPress.label31 (다음 스텝 3번 층 또는 여덟 측정 층 투표)
                f = min(p.spec)
                self.cur[b] = p.label31(self.cur, lambda: self.classify(self.phi[f][t].item(), p.spec[f]))
            n0 = len(s["types"])
            s["acts"] = p.plan_band(s, self.cur[b] if t > 1 else None, len(L))
            s["tc"] = len(s["types"]) > n0 and s["types"][-1] == "T"         # 이 묶음에서 이번 스텝에 T 구간이 닫혔다 (생각 전환)
        if self.fq and s["tc"]:
            L.fade(self.fq["fade"])
        for a in s["acts"]:
            if a[0] == "assign":
                L.assign(s["segs"][a[1]]["type"])
            elif a[0] == "quant":
                L.quant(a[1], a[2], s["segs"][a[2]]["type"])
            else:
                L.evict(a[1], a[2])
        assert len(L) == s["cache_len"][-1]
        self.rows = [self.rows[0] + L.nb, self.rows[1] + 1, max(self.rows[2], L.nb)]
        if l == len(self.layers) - 1:
            p.log["cache_len"].append(sum(n * g["cache_len"][-1] for n, g in p.log["bands"].values()) / len(self.layers))
        c = self.clock[-1]
        c[1] += t2 - te
        c[2] += t3 - ts
        c[3] += t1 - t0 + self.now() - t3
        if self.fq:
            c[4] += te - t1 + ts - t2
        return out.to(mdev)


class RealBuffer(Real4):
    """BufferPress 와 같은 계획 + 진짜 저장. run_e4 가 읽는 last_log·quant·tau·budget·retain·make_cache·stats 를 맞춰 둔다."""

    def __init__(self, max_tokens, press, fns, classify, attn=None, freq=None):
        self.max_tokens, self.p, self.fns, self.classify, self.attn, self.freq = max_tokens, press, fns, classify, attn, freq
        self.budget, self.retain, self.tau = press.budget, press.retain, press.tau
        self.engine, self.last_log, self.mdev, self.code = None, None, None, None

    @contextmanager
    def __call__(self, model):
        attn = self.attn or ("triton" if model.device.type == "cuda" else "fused")
        dev = "cpu" if model.device.type == "mps" else model.device     # Mac GPU 는 1바이트 스케일(float8)을 못 담아 KV·어텐션은 CPU 에 둔다
        self.engine = BufEngine(model.config, model.dtype, self.max_tokens, self.p, self.fns, self.classify, attn, dev, self.freq)
        if self.freq:
            import freq_attn                         # 지문에 들어가게 여기서 읽어 둔다 (컴파일은 첫 호출 때)
        self.mdev, self.code = str(model.device), code_sig()
        prev = model.config._attn_implementation
        attach(model, self.engine)
        try:
            yield
        finally:
            self.last_log = self.p.log
            model.set_attn_implementation(prev)

    def stats(self):
        """Real4.stats 에 이 방식이 더 쓰는 것을 더한다: 슬롯마다 들어온 스텝(4바이트), 대기 줄(16비트로 기다리는 토큰)."""
        d = super().stats()
        d.pop("cache_len")                           # 층마다 길이가 달라 0번 층 길이는 쓰지 않는다 (log_summary 의 층 가중 평균을 쓴다)
        E = self.engine
        tok = lambda L: L.pk.shape[0] * L.pk.shape[2] * L.pk.element_size() * 2
        d["kv_bytes_live"] += sum(4 * int(p.bt.live_mask.sum()) for L in E.layers for p in L.pools.values())
        d["kv_bytes_alloc"] += sum(b.numel() * 4 for L in E.layers for b in L.born.values())
        d["kv_bytes_waiting"] = sum(L.nb * tok(L) for L in E.layers)              # 끝났을 때 대기 줄이 차지한 바이트 (kv_bytes_live 에 들어 있다)
        d["waiting_rows_mean"], d["waiting_rows_max"] = E.rows[0] / max(E.rows[1], 1), E.rows[2]
        d.update(timing(E.clock, self.p.log["cache_len"]), attn=E.attn, timing_sync=E.sync, threads=torch.get_num_threads(), kv_device=str(E.dev),
                 # 어텐션 커널과 그 스레드 설정: freq_attn 은 Mac 에서 KV 헤드별로 나눠 돌고(KV_ATTN_THREADS=1 이면 한 코어), ventuno_attn 은 Mac 에서 한 코어다. 시간을 견줄 때 본다
                 attn_kernel=("freq_attn" if E.fq else "ventuno_attn") if E.attn == "fused" else E.attn, attn_threads_env=os.environ.get("KV_ATTN_THREADS"),
                 model_device=self.mdev, code=self.code,                           # 모델이 있던 장치, 이 실행이 읽은 코드의 지문 (code_sig)
                 kmeans=dict(zip(("calls", "sum_n", "sum_nk"), map(sum, zip(*(L.km for L in E.layers))))),
                 select_s=sum(L.sel_s for L in E.layers),                          # 남길 토큰을 고르는 데 쓴 시간 (모든 층 합, 초)
                 rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024),
                 footprint_peak_bytes=footprint_peak())                            # Mac 에서 프로세스가 실제로 쓴 최대 메모리. 메모리를 말할 때는 이 값을 쓴다 (rss 는 GPU·압축분이 빠진다)
        alive = lambda L: sorted(L.rtm + [x for k, p in L.pools.items() for x in
                                          L.born[k][:p.k.shape[0]][torch.from_numpy(p.bt.live_mask.reshape(-1)[:p.k.shape[0]]).to(E.dev) != 0].tolist()])
        # 끝났을 때 살아 있는 생성 토큰이 들어온 스텝 (스텝 t = 생성 토큰 t 번째). 층 묶음마다 측정 층 하나씩 + 31번 층
        d["survivors"] = {l: alive(E.layers[l]) for l in sorted({b if b >= 0 else len(E.layers) - 1 for b in self.p.st})}
        if E.fq:                                     # 점수 두 개(S·E, 4바이트씩)가 슬롯마다 더 든다
            n_live = sum(int(p.bt.live_mask.sum()) for L in E.layers for p in L.pools.values())
            alloc = sum(x.numel() * 4 for L in E.layers for a in (L.S, L.E) for x in a.values())
            d["kv_bytes_live"] += 8 * n_live
            d["kv_bytes_alloc"] += alloc
            if E.fq.get("group"):                    # 묶음 번호(2바이트)가 슬롯마다 더 든다
                d["kv_bytes_live"] += 2 * n_live
                d["kv_bytes_alloc"] += sum(x.numel() * 2 for L in E.layers for x in L.grp.values())
            st =[sum(x) for x in zip(*(L.sel for L in E.layers))]
            tot = [sum(L.tot[k][j] for L in E.layers for k in BITS) for j in (0, 1)]
            d["freq"] = dict(E.fq, score_bytes_live=8 * n_live, score_bytes_alloc=alloc, picks=st[0], candidates=st[1], dropped=st[2], ties=st[6],
                             dropped_age_rank=st[3] / max(st[2], 1),           # 버린 토큰의 나이 순위 평균 (0 = 구간에서 가장 오래된, 1 = 가장 새것)
                             kept_score=st[4] / max(st[1] - st[2], 1), dropped_score=st[5] / max(st[2], 1),   # 주의: 높은 것을 남기므로 남긴 쪽이 높은 것은 당연하다
                             seen_share=tot[1] / max(tot[0], 1),               # 풀에 있는 토큰이 셀 수 있었던 스텝 가운데 '봤다'였던 비율 (모든 층·스텝)
                             # 층마다: 고른 횟수, 후보 수, 버린 수, 버린 토큰의 나이 순위 합, 남긴 점수 합, 버린 점수 합, 경계 동점 횟수,
                             #         4비트 풀의 [셀 수 있었던 슬롯·스텝, 그중 봤다], 2비트 풀의 [같은 둘]
                             layers=[[round(x, 3) for x in L.sel] + [L.tot[k][j] for k in BITS for j in (0, 1)] for L in E.layers])
        return d


def footprint_peak():
    """이 프로세스가 지금까지 쓴 메모리의 최댓값 (바이트). Mac 만 잰다 (다른 곳은 None).
    활성 상태 보기의 '메모리'와 같은 값(phys_footprint)이라, ru_maxrss 가 빼먹는 GPU 메모리(mps 에 올린 모델 가중치)와 압축·스왑된 메모리까지 센다.
    2026-12-06: ru_maxrss 로 1GB 라고 적힌 실행들이 실제로는 수십 GB 였다 (메모리가 빠듯하면 안 쓰는 조각이 바로 압축돼 rss 에서 빠진다)."""
    if sys.platform != "darwin":
        return None
    import ctypes
    buf = (ctypes.c_uint64 * 64)()                   # rusage_info_v4: 앞 16바이트(uuid) 뒤로 uint64 들. 그중 28번째가 ri_lifetime_max_phys_footprint
    assert ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 4, ctypes.byref(buf)) == 0
    return buf[2 + 28]


def code_sig():
    """이 프로세스가 지금까지 읽은 저장소 안 파이썬 파일과 C++ 커널 소스의 지문 (12자). 결과 줄에 남겨, 긴 대기열 도중에 코드가 바뀌었는지 나중에 알 수 있게 한다."""
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    files = {os.path.abspath(f) for m in list(sys.modules.values()) for f in [getattr(m, "__file__", None)] if f}
    files = {f for f in files if f.startswith(root + os.sep) and os.sep + ".venv" not in f and os.path.isfile(f)}    # torch._classes 처럼 파일이 없는 가짜 모듈이 있다
    files |= {f for f in (os.path.join(root, "ondevice", "ventuno_attn.cpp"), os.path.join(here, "freq_attn.cpp")) if os.path.exists(f)}
    h = hashlib.sha1()
    for f in sorted(files):
        h.update(os.path.relpath(f, root).encode() + b"\0" + open(f, "rb").read())
    return h.hexdigest()[:12]


def progress(clock, cache_len, every=512):
    """실행 중 로그에 남기는 한 줄: 최근 every 스텝의 토큰당 시간과 그 몫 (ms)."""
    a = clock[-every - 1:]
    ms = lambda i: sum(r[i] for r in a[:-1]) / every * 1e3
    return (f"[진행] {len(clock) - 1}토큰 | 최근 {every}토큰: 토큰당 {(a[-1][0] - a[0][0]) / every * 1e3:.0f}ms "
            f"(어텐션 {ms(1):.0f}, 희소도 재기 {ms(2):.0f}, 캐시 관리 {ms(3):.0f}{f', 점수 기록 {ms(4):.0f}' if len(a[0]) > 4 else ''}) "
            f"| 평균 캐시 {cache_len:.0f} | 시작 후 {(a[-1][0] - clock[0][0]) / 60:.1f}분 | {strftime('%H:%M')}")


def timing(clock, cache_len, every=512):
    """스텝 시작 시각의 차 = 토큰 하나 만드는 시간(TPOT, 모델 전체 + 샘플링 포함). 마지막 스텝은 끝 시각이 없어 뺀다.
    rest = TPOT 에서 엔진 안 세 부분을 뺀 것 (모델의 가중치 곱·정규화·샘플링·파이썬)."""
    c = torch.tensor(clock, dtype=torch.float64)
    if len(c) < 3:
        return {}
    step, parts = (c[1:, 0] - c[:-1, 0]) * 1e3, c[:-1, 1:] * 1e3
    q = torch.quantile(step, torch.tensor([0.5, 0.9, 0.99], dtype=torch.float64)).tolist()
    m = parts.mean(0).tolist()
    cl = torch.tensor(cache_len[:len(step)], dtype=torch.float64)
    rows = [[i + len(s), s.mean().item(), *parts[i:i + every].mean(0).tolist(), cl[i:i + every].mean().item()]
            for i in range(0, len(step), every) for s in [step[i:i + every]]]
    return {"tpot_ms": dict(mean=step.mean().item(), p50=q[0], p90=q[1], p99=q[2], max=step.max().item()),
            "tpot_parts_ms": dict(attention=m[0], measure=m[1], manage=m[2], **({"score": m[3]} if len(m) > 3 else {}), rest=step.mean().item() - sum(m)),
            "tpot_curve": [[round(x, 3) for x in r] for r in rows]}     # 512스텝마다 [끝 스텝, TPOT, 어텐션, 재기, 관리, (freq 면 점수 기록,) 평균 캐시 길이]
