"""구간 단위 여러 층 판정(8층 투표·2층 판정)과 그 두 변형을 진짜 2·4비트 저장으로 돌린다.
(2026-12-06 사용자: "8층투표랑 2층판정도 실제 2 4비트로 묶어서 저장하게 해", "앞으로 가짜양자화는 절대 하지마")

저장은 ondevice.ventuno_cache 그대로다: 층마다 프롬프트(모델 정밀도) + 열린 묶음 16칸(모델 정밀도) + 4비트 풀(R·E 구간) + 2비트 풀(T 구간), 퇴출은 빈칸 표시.
계획도 그쪽 Plan(= thinkv.press.ThinKVPress.plan_step)이고 라벨만 여러 층 투표로 바꾼다. 버퍼 방식(real_buffer.py)과 다른 점은 구간이
'연속한 128토큰'이고 라벨이 구간마다 한 번이라는 것이다.

  설정                     라벨                                                    줄일 때 남기는 것
  thinkv_vote8             여덟 측정 층의 투표, 모든 층이 같은 라벨                그 구간 키의 K-평균 대표
  thinkv_max_30_top5_7     두 층(7·30번). 둘 다 T 일 때만 T                        K-평균 대표
  thinkv_cumvote31         층 l = 0번 ~ l번 층의 투표. 층마다 계획이 따로 (cum)     K-평균 대표
  thinkv_vote8_chunk4      여덟 층 투표                                            연속한 4토큰 조각을 어텐션 점수로 통째로 (chunk)

희소도는 라벨에 쓰이는 스텝(구간의 마지막 스텝, 128스텝에 한 번)에만 잰다. 값은 run_calib.FN 과 같은 정의다.
어텐션은 freq_attn 의 C++ 융합 커널(KV 헤드별로 나눠 돈다)이고, chunk 면 같은 커널이 '어느 칸을 봤는지' 행도 낸다.
점수(chunk)는 real_buffer.BufLayer 와 같은 정의다: 풀 슬롯마다 봤다 흔적 S·있었던 흔적 E, 전환(T) 구간이 닫히면 × fade, 점수 = (S + 1) / (E + 1).
Mac 은 모델이 GPU(mps), KV·어텐션은 CPU 다 (1바이트 스케일 형식이 mps 에 없다). GPU 서버(cuda, Triton 커널) 길은 넣어 뒀지만 돌려 보지 않았다.

실행·검사는 vote_variants.py 로 한다.
"""
import os
import resource
import sys
from contextlib import contextmanager
from time import perf_counter

import torch

from gpu4bit.real4 import Real4
from ondevice.ventuno_cache import TYPE, Layer, Plan, _grow, attach, eager
from ondevice.ventuno_quant import BITS, G
from real_buffer import GROUP, code_sig, footprint_peak, order_chunk, progress, timing
from thinkv.kmeans import select_representative_tokens

SURV = (3, 9, 13, 14, 18, 19, 24, 30, 31)      # 끝에 살아남은 토큰(들어온 스텝)을 결과에 남기는 층


def phi_dense(q, K, scaling, ref, win):
    """run_calib.FN[ref, win] 과 같은 값. q [Hq, D] 이번 토큰, K [Hkv, n, D] 논리 순서 키(이번 토큰 포함).
    최근 win 칸(앞 4칸·마지막 8칸 제외)에서 점수가 기준(최댓값 또는 상위 5개 평균)의 1% 미만인 칸의 비율."""
    g = K.shape[1] - 1
    lo, hi = max(4, g - (win - 1)), g - 8
    if hi - lo + 1 < (1 if (ref, win) == ("max", 256) else 16):
        return float("nan")
    s = (q.view(K.shape[0], q.shape[0] // K.shape[0], -1) @ K[:, lo:hi + 1].transpose(-1, -2)) * scaling
    row = s.float().amax(1).softmax(-1).mean(0)
    return (row < 0.01 * (row.topk(5).values.mean() if ref == "top5" else row.amax())).float().mean().item()


class ComboPlan(Plan):
    """구간 m 의 라벨 = 직전 구간 마지막 스텝에 잰 측정 층들의 라벨(each[m - 2], 엔진이 구간이 바뀔 때 한 번 채운다)을 투표한 것.
    voters: 표를 내는 측정 층의 자리 번호들 (None 이면 전부). main_phi: 구간마다 주 층의 희소도 (로그용)."""

    def __init__(self, each, main_phi, combine, voters=None, **kw):
        super().__init__(**kw)
        self.each, self.main_phi, self.combine, self.voters = each, main_phi, combine, voters

    def _label(self, m):
        lab, phi = "R", float("nan")
        if m > 1:
            labs, phi = self.each[m - 2], self.main_phi[m - 2]
            lab = self.combine(*(labs if self.voters is None else [labs[i] for i in self.voters]))
        self.log["labels"].append(lab)
        self.log["phi_block"].append(phi)
        return lab


class ComboLayer(Layer):
    """ondevice 의 Layer + 슬롯마다 들어온 스텝(born). chunk 면 슬롯마다 봤다 흔적 S·있었던 흔적 E·조각 번호 grp 도 든다."""

    def __init__(self, hkv, d, dtype, max_tokens, device, chunk=None):
        super().__init__(hkv, d, dtype, max_tokens, device)
        self.ck = chunk
        z = lambda dt: {kind: torch.zeros(0, dtype=dt, device=device) for kind in BITS}
        self.born, self.S, self.E, self.grp = z(torch.int32), z(torch.float32), z(torch.float32), z(torch.int16)
        self.bst = []                                # 열린 묶음의 줄마다 들어온 스텝
        self.el, self.pel = {}, None                 # 이번 스텝에 '봤는지'를 셀 칸: 풀마다, 프롬프트
        self.km, self.sel_s, self.picks = [0, 0, 0], 0.0, 0     # K-평균 [횟수, 토큰 수 합, 토큰 수 × 군집 수 합], 고르는 데 쓴 초, 조각으로 고른 횟수

    def add(self, k, v, t):
        self.bk[:, self.nb], self.bv[:, self.nb] = k, v
        self.nb += 1
        self.bst.append(t)

    def quant(self, kind, seg, ttype):
        super().quant(kind, seg, ttype)              # 열린 묶음 16칸을 풀에 넣는다
        pool, dev, slots = self.pools[kind], self.bk.device, self.segs[seg][1].slots
        new, n = torch.tensor(slots[-G:], device=dev), self.pools[kind].k.shape[0]
        self.born[kind] = _grow(self.born[kind], n, pool.cap)
        self.born[kind][new] = torch.tensor(self.bst, dtype=torch.int32, device=dev)
        self.bst = []
        if self.ck:                                  # 슬롯을 다시 쓰는 경우가 있어 들어올 때마다 0 으로. 조각 번호 = 구간 안 순서 ÷ 4 (구간은 닫히기 전에는 줄지 않는다)
            for a in (self.S, self.E):
                a[kind] = _grow(a[kind], n, pool.cap)
                a[kind][new] = 0
            self.grp[kind] = _grow(self.grp[kind], n, pool.cap)
            base = len(slots) - G
            self.grp[kind][new] = (torch.arange(base, base + G, device=dev) // GROUP).to(torch.int16)

    def evict(self, seg, new):
        """구간 seg 를 new 개로 줄인다. chunk 면 조각 점수가 높은 조각부터 통째로(경계 조각만 일부), 아니면 그 구간의 (풀어 낸) 키로 K-평균."""
        pool, s = self.segs[seg]
        slots, t0 = list(s.slots), perf_counter()
        if not new:
            keep = set()
        elif self.ck:
            ii = torch.tensor(slots, device=self.bk.device)
            sc = ((self.S[pool.kind][ii] + 1) / (self.E[pool.kind][ii] + 1)).tolist()
            keep = set(order_chunk(sc, self.born[pool.kind][ii].tolist(), self.grp[pool.kind][ii].tolist())[:new])
            self.picks += 1
        else:
            keep = set(select_representative_tokens(pool.dense(slots, self.pk.dtype)[0], new).tolist())
            if new < len(slots):
                self.km = [self.km[0] + 1, self.km[1] + len(slots), self.km[2] + len(slots) * new]
        self.sel_s += perf_counter() - t0
        pool.evict([x for j, x in enumerate(slots) if j not in keep])

    def elig(self, t):
        """이번 스텝(t)에 '봤는지'를 셀 수 있는 칸 [n] bool. 열 순서는 freq_attn 과 같다 (프롬프트 → 열린 묶음 → 풀 슬롯).
        희소도처럼 프롬프트 앞 4칸과 가장 최근 8개(이번 토큰 포함)는 뺀다. 죽은 슬롯·빈 슬롯도 뺀다."""
        dev = self.bk.device
        if self.pel is None:
            self.pel = torch.arange(self.pk.shape[1], device=dev) >= 4
        parts = [self.pel, torch.tensor(self.bst, dtype=torch.int32, device=dev) <= t - 8]
        for kind, pool in self.pools.items():
            S = pool.k.shape[0]
            live = torch.from_numpy(pool.bt.live_mask.reshape(-1)[:S]).to(dev)
            self.el[kind] = (live != 0) & (self.born[kind][:S] <= t - 8)
            parts.append(self.el[kind])
        return torch.cat(parts)

    def see(self, row):
        """이번 스텝의 행 [n] 으로 풀 슬롯의 S·E 를 올린다. 봤다 = 행 최댓값의 1% 이상."""
        off, thr = self.pk.shape[1] + self.nb, 0.01 * row.max()
        for kind, pool in self.pools.items():
            S = pool.k.shape[0]
            if S:
                el = self.el[kind]
                self.E[kind][:S] += el
                self.S[kind][:S] += (row[off:off + S] >= thr) & el
            off += S

    def fade(self, f):
        for a in (self.S, self.E):
            for x in a.values():
                x *= f

    def alive(self):
        """살아 있는 생성 토큰이 들어온 스텝 (작은 것부터)."""
        out = list(self.bst)
        for kind, p in self.pools.items():
            S = p.k.shape[0]
            out += self.born[kind][:S][torch.from_numpy(p.bt.live_mask.reshape(-1)[:S]).to(self.bk.device) != 0].tolist()
        return sorted(out)


class ComboEngine:
    """층마다 KV 저장 + 퇴출 + decode 어텐션. plans: 대 -> ComboPlan, band: 층 -> 대 (보통은 대 하나. cum 이면 층마다).
    spec: 측정 층 -> 문턱 (labels_each 의 글자 순서), fns: 측정 층 -> (기준, 창)."""

    def __init__(self, cfg, dtype, max_tokens, plans, band, spec, fns, classify, each, main_phi, attn, device, chunk=None):
        d = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.layers = [ComboLayer(cfg.num_key_value_heads, d, dtype, max_tokens, device, chunk) for _ in range(cfg.num_hidden_layers)]
        self.plans, self.band, self.first = plans, band, {b: band.index(b) for b in plans}
        self.spec, self.fns, self.classify, self.each, self.main_phi = spec, fns, classify, each, main_phi
        self.tau = next(iter(plans.values())).tau
        self.attn, self.dev, self.chunk = attn, torch.device(device), chunk
        self.t, self.vals, self.acts, self.tc = 0, {}, {}, {}
        self.clock = []                              # 스텝마다 [시작 시각, 어텐션, 희소도 재기, 캐시 관리(, 점수 기록)] 초
        self.cache_len = []                          # 스텝마다 층 평균 캐시 길이 (퇴출 뒤)
        self.rows = [0, 0]                           # 열린 묶음 길이의 합, 센 횟수 (연산량 계산용)

    def prefill(self, l, k, v):
        L = self.layers[l]
        L.pk, L.pv = torch.cat([L.pk, k.to(self.dev)], 1), torch.cat([L.pv, v.to(self.dev)], 1)

    def measure(self, l, q, scaling):
        """측정 층 l 의 이번 스텝 희소도. 128스텝에 한 번이라 캐시를 통째로 푼다."""
        return phi_dense(q, self.layers[l].dense()[0], scaling, *self.fns[l])

    def attend(self, l, q, k, v, scaling):
        """decode 토큰 하나. q [Hq, D], k·v [Hkv, D] → 어텐션 출력 [Hq, D]. 순서는 ThinKVPress 와 같다: 넣기 → 어텐션 → (16칸이 차면) 양자화 → 퇴출."""
        L, mdev = self.layers[l], q.device
        if mdev != self.dev:                         # 모델이 Mac GPU 에 있으면 이번 토큰의 q·k·v 만 CPU 로 가져오고 출력만 돌려보낸다
            q, k, v = q.to(self.dev), k.to(self.dev), v.to(self.dev)
        t0 = perf_counter()
        if l == 0:
            self.t += 1
            self.clock.append([t0, 0.0, 0.0, 0.0] + [0.0] * bool(self.chunk))
            if len(self.clock) % 512 == 1 and self.t > 1:
                print(progress(self.clock, self.cache_len[-1]), flush=True)
            if self.t > 1 and (self.t - 1) % self.tau == 0:      # 새 구간이 시작한다: 직전 스텝(앞 구간의 마지막 스텝)에 잰 값으로 층마다 라벨
                self.each.append("".join(self.classify(self.vals[M], th) for M, th in self.spec.items()))
                self.main_phi.append(self.vals[next(iter(self.spec))])
        t = self.t
        L.add(k, v, t)
        t1 = perf_counter()
        el = L.elig(t) if self.chunk else None
        te, row = perf_counter(), None
        if self.attn == "torch":                     # 검사용: 풀어서 PyTorch 로 (가짜 양자화 길과 비트까지 같아야 한다)
            out = eager(q, *L.dense(), scaling)
        elif self.attn == "triton":
            from gpu4bit.triton_attn import attend as triton_attend
            out = triton_attend(L, q, scaling).to(q.dtype)
        else:
            from freq_attn import freq_rows
            out, row = freq_rows(L, q, scaling, el)
            out = out.to(q.dtype)
        t2 = perf_counter()
        if self.chunk:
            if row is None:
                from freq_attn import torch_row
                row = torch_row(L, q, scaling, el)
            L.see(row)
        ts = perf_counter()
        if l in self.fns and t % self.tau == 0:      # 라벨에 쓰이는 스텝에만 잰다
            self.vals[l] = self.measure(l, q, scaling)
        t3 = perf_counter()
        b = self.band[l]
        plan = self.plans[b]
        if l == self.first[b]:                       # 계획은 대의 첫 층에서 한 번 세우고 그 대의 층들이 같이 쓴다
            n0 = len(plan.segments)
            self.acts[b] = plan.step(t, len(L))
            self.tc[b] = n0 > 0 and len(plan.segments) > n0 and plan.segments[-2]["type"] == "T"    # 이번 스텝에 T 구간이 닫혔다 (생각 전환)
        if self.chunk and self.tc[b]:
            L.fade(self.chunk["fade"])
        seg = len(plan.segments) - 1
        for a in self.acts[b]:
            if a[0] == "quant":
                L.quant(a[1], seg, TYPE[plan.segments[seg]["type"]])
            else:
                L.evict(a[1], a[2])
        assert len(L) == plan.log["cache_len"][-1], (l, len(L), plan.log["cache_len"][-1])
        self.rows = [self.rows[0] + L.nb, self.rows[1] + 1]
        if l == len(self.layers) - 1:
            self.cache_len.append(sum(len(x) for x in self.layers) / len(self.layers))
        c = self.clock[-1]
        c[1] += t2 - te
        c[2] += t3 - ts
        c[3] += t1 - t0 + perf_counter() - t3
        if self.chunk:
            c[4] += te - t1 + ts - t2
        return out.to(mdev)


class RealCombo(Real4):
    """여러 층 판정 + 진짜 저장. run_e4 가 읽는 last_log·quant·tau·budget·retain·make_cache·stats 를 맞춰 둔다.
    combo: run_calib.COMBOS 의 한 줄 (주 층, 기준, 문턱, [(층, 기준, 문턱, 창), ...])."""

    quant = "tbq"

    def __init__(self, max_tokens, combo, classify, combine, budget, retain, tau=128, seed=0, cum=False, chunk=None, attn=None):
        self.max_tokens, self.classify, self.combine = max_tokens, classify, combine
        self.budget, self.retain, self.tau, self.seed, self.cum, self.chunk, self.attn = budget, tuple(retain), tau, seed, cum, chunk, attn
        self.spec = {combo[0]: combo[2], **{L: th for L, _, th, _ in combo[3]}}
        self.fns = {combo[0]: (combo[1], 256), **{L: (ref, win) for L, ref, _, win in combo[3]}}
        self.engine, self.last_log, self.mdev, self.code = None, None, None, None

    @contextmanager
    def __call__(self, model):
        nL, order = model.config.num_hidden_layers, list(self.spec)
        each, main_phi = [], []
        mk = lambda voters: ComboPlan(each, main_phi, self.combine, voters, tau=self.tau, budget=self.budget, retain=self.retain, seed=self.seed)
        if self.cum:                                 # 층 l 의 대 = l 이하에서 가장 깊은 측정 층. 그 대의 표 = 그 층 이하의 측정 층 전부
            band = [max((M for M in order if M <= l), default=min(order)) for l in range(nL)]
            plans = {b: mk([i for i, M in enumerate(order) if M <= b]) for b in sorted(set(band))}
        else:
            band, plans = [0] * nL, {0: mk(None)}
        attn = self.attn or ("triton" if model.device.type == "cuda" else "fused")
        dev = "cpu" if model.device.type == "mps" else model.device     # Mac GPU 는 1바이트 스케일(float8)을 못 담아 KV·어텐션은 CPU 에 둔다
        E = self.engine = ComboEngine(model.config, model.dtype, self.max_tokens, plans, band, self.spec, self.fns, self.classify, each, main_phi, attn, dev, self.chunk)
        import freq_attn                             # noqa: F401  지문(code_sig)에 들어가게 여기서 읽어 둔다
        self.mdev, self.code = str(model.device), code_sig()
        prev = model.config._attn_implementation
        attach(model, E)
        try:
            yield
        finally:
            top = plans[band[-1]].log                # 가장 깊은 대 (cum 이면 모든 측정 층의 투표)
            self.last_log = {"labels": top["labels"], "phi_block": top["phi_block"], "cache_len": E.cache_len if self.cum else top["cache_len"], "labels_each": each}
            if self.cum:
                self.last_log["bands"] = {b: (band.count(b), p.log) for b, p in plans.items()}
            model.set_attn_implementation(prev)

    def stats(self):
        """Real4.stats 에 이 방식이 더 쓰는 것을 더한다: 슬롯마다 들어온 스텝(4바이트), chunk 면 점수 둘(8바이트)과 조각 번호(2바이트)."""
        d, E = super().stats(), self.engine
        n_live = sum(int(p.bt.live_mask.sum()) for L in E.layers for p in L.pools.values())
        per = 4 + (10 if E.chunk else 0)
        d["cache_len"] = round(sum(len(L) for L in E.layers) / len(E.layers))
        d["kv_bytes_live"] += per * n_live
        d["kv_bytes_alloc"] += sum(x.numel() * x.element_size() for L in E.layers for a in ((L.born, L.S, L.E, L.grp) if E.chunk else (L.born,)) for x in a.values())
        d.update(timing(E.clock, E.cache_len), select="chunk4" if E.chunk else "kmeans", labels_scheme="cumulative" if self.cum else "vote",
                 waiting_rows_mean=E.rows[0] / max(E.rows[1], 1), attn=E.attn, attn_kernel="freq_attn" if E.attn == "fused" else E.attn,
                 attn_threads_env=os.environ.get("KV_ATTN_THREADS"), threads=torch.get_num_threads(), kv_device=str(E.dev), model_device=self.mdev, code=self.code,
                 kmeans=dict(zip(("calls", "sum_n", "sum_nk"), map(sum, zip(*(L.km for L in E.layers))))), select_s=sum(L.sel_s for L in E.layers),
                 rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024),
                 footprint_peak_bytes=footprint_peak(), survivors={l: E.layers[l].alive() for l in SURV if l < len(E.layers)})
        if E.chunk:
            d["chunk"] = dict(E.chunk, group=GROUP, picks=sum(L.picks for L in E.layers), score_bytes_live=10 * n_live)
        return d
