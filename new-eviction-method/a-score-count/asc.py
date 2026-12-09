"""점수 세기 퇴출 (a-score-count): 어텐션을 적게 받은 횟수를 토큰마다 세어, 많이 세어진 출력 토큰부터 버린다.

KV 캐시는 처음에 한 번 잡는 고정 크기 "칸 풀"이다. 버린 칸은 옮기지 않고 그 자리에 새 토큰을 덮어쓴다(CT).
칸에는 실제 4비트 코드를 넣는다. 풀면 thinkv.quant.fq_nvfp4 와 비트까지 같다(= 기존 uniform4 설정).

  한 스텝: 층마다 [새 토큰을 버퍼에 넣고 -> 풀을 풀어 어텐션 -> 칸마다 받은 어텐션(헤드 평균)을 적는다]
           마지막 층 뒤에  ① 그 스텝의 희소도(층 24)로 정한 k개, 곧 어텐션이 가장 낮은 k개의 카운트를 +1
                           ② 버퍼가 16개 차면: 빈칸이 16개 미만일 때 카운트가 높은 순으로 evict_block 개를 버리고
                              카운트를 모두 0으로, 그 다음 버퍼 16개를 4비트로 빈칸에 써넣는다
  프롬프트와 버퍼(가장 최근 16개 이하)는 원래 정밀도로 두고 버리지 않는다. 층마다 버리는 토큰은 다르고 개수는 같다.

검사(진짜 모델 없이): test_asc.py   서버 실행: run.py, run_gpu.sh   정한 숫자와 이유: README.md
"""
import functools
import sys
import time
import weakref
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers import AttentionInterface
from transformers.cache_utils import Cache, CacheLayerMixin
from transformers.models.llama.modeling_llama import eager_attention_forward

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))       # 레포 루트 (import thinkv)
from thinkv.quant import BOUND, GRID, G  # noqa: E402  격자·경계·묶음 크기(16)는 기존 양자화 것을 그대로 쓴다

NAME = "asc_pool"      # from_pretrained(..., attn_implementation=NAME)
ACTIVE = None          # 지금 생성에 쓰는 PoolCache. 어텐션 함수는 캐시를 인자로 받지 못해 여기서 찾는다 (use 가 넣는다)
M = 1 << 22            # 퇴출 순서 키에서 위치가 차지하는 자리 (위치 < M)


# ------------------------------------------------------------------------------------------ 4비트 저장
@functools.cache
def tables(device):
    c, b = torch.arange(16), torch.arange(256)
    val = torch.where(c >= 8, -GRID[c & 7], GRID[c & 7])                            # 4비트 코드 -> 격자 값 (8 = 부호)
    lut2 = torch.stack([val[b & 15], val[b >> 4]], -1)                              # 바이트 하나 = 코드 둘
    e4m3 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()   # 스케일 바이트 -> 값
    return lut2.to(device), e4m3.to(device), BOUND.to(device)


def encode(x, axis):
    """x (L, Hkv, 16, D) -> 코드 (L, Hkv, 16, D/2) uint8, 스케일 바이트, glob (L,). 층 하나가 fq_nvfp4 호출 한 번과 같다.
    axis=-2 (키): 채널마다 토큰 16개가 스케일 하나, 바이트 (L, Hkv, D).  axis=-1 (값): 토큰마다 채널 16개, (L, Hkv, 16, D/16)."""
    g = x.float().unflatten(axis, (-1, G))
    s_raw = g.abs().amax(axis, keepdim=True) / 6
    glob = (s_raw.flatten(1).amax(1) / 448).clamp_min(1e-12)
    gb = glob.view(-1, *[1] * (g.dim() - 1))
    byte = (s_raw / gb).to(torch.float8_e4m3fn).view(torch.uint8)
    y = g / scale(byte, gb)
    code = (torch.bucketize(y.abs(), tables(x.device)[2]) | ((y < 0) << 3)).flatten(axis - 1, axis)
    packed = (code[..., ::2] | (code[..., 1::2] << 4)).to(torch.uint8)
    return packed, (byte[:, :, 0, 0] if axis == -2 else byte[..., 0]), glob


def grid(packed):                    # 코드 (..., D/2) -> 격자 값 (..., D) float32, 스케일을 곱하기 전
    return tables(packed.device)[0][packed.long()].flatten(-2)


def scale(byte, glob):               # 스케일 바이트와 glob(바이트에 맞춰 퍼지는 모양) -> 실제 스케일
    return (tables(byte.device)[1][byte.long()] * glob).clamp_min(1e-12)


def roundtrip(x, axis):
    """encode 했다가 푼 값. 층마다 fq_nvfp4(x[l:l+1], axis) 와 비트까지 같아야 한다 (test_asc.py, run.py 의 장치 검사)."""
    p, b, g = encode(x, axis)
    if axis == -2:
        y = grid(p) * scale(b, g[:, None, None])[:, :, None]
    else:
        y = (grid(p).unflatten(-1, (-1, G)) * scale(b, g[:, None, None, None])[..., None]).flatten(-2)
    return y.to(x.dtype)


# ------------------------------------------------------------------------------------------ 방법의 숫자
def n_low(phi, n, phi_range=(0.10, 0.65), frac=(0.25, 0.05)):
    """이번 스텝에 "어텐션이 낮다"고 셀 토큰 수. 희소도가 phi_range[0] 이하면 후보 n개의 frac[0],
    phi_range[1] 이상이면 frac[1], 그 사이는 직선. 희소도를 못 잰 스텝(nan)은 세지 않는다."""
    if phi != phi:
        return 0
    w = min(max((phi - phi_range[0]) / (phi_range[1] - phi_range[0]), 0.0), 1.0)
    return round((frac[0] + (frac[1] - frac[0]) * w) * n)


# ------------------------------------------------------------------------------------------ 고르는 비용 재기
class Meter:
    """퇴출 대상을 고르는 데 쓴 시간과, 그동안 GPU 에 잠깐 더 잡힌 메모리를 구간 이름별로 모은다.
    GPU 는 일을 받아 두고 나중에 하므로, 구간 앞뒤에서 끝나기를 기다렸다가 잰다. 그만큼 생성이 조금 느려지지만 내는 토큰은 같다.
    기존 ThinKV 퇴출도 같은 것으로 잰다 (run_thinkv.py)."""

    def __init__(self):
        self.cuda = torch.cuda.is_available()
        self.clear()

    def clear(self):
        self.s, self.n, self.peak, self.top = defaultdict(float), defaultdict(int), defaultdict(int), 0

    @contextmanager
    def __call__(self, name):
        if self.cuda:
            torch.cuda.synchronize()
            self.top = max(self.top, torch.cuda.max_memory_allocated())    # 최대치 기록을 지우기 전에 챙긴다 (run.py 의 cuda_peak_mib 용)
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        yield
        if self.cuda:
            torch.cuda.synchronize()
        self.s[name] += time.perf_counter() - t0
        self.n[name] += 1
        if self.cuda:
            self.peak[name] = max(self.peak[name], torch.cuda.max_memory_allocated() - base)

    def fields(self):                          # 결과 한 줄에 붙는 칸. 뜻은 README "고르는 비용"
        return dict(select_s={k: round(v, 4) for k, v in self.s.items()}, select_calls=dict(self.n), select_peak_bytes=dict(self.peak))


# ------------------------------------------------------------------------------------------ 캐시
class PoolLayer(CacheLayerMixin):
    """transformers 가 층마다 하나씩 요구하는 껍데기. 상태는 전부 PoolCache 가 층을 쌓은 텐서로 갖는다."""
    is_sliding = False

    def __init__(self, cache, idx):
        super().__init__()
        self.c, self.idx = weakref.proxy(cache), idx   # 약한 참조: 서로 붙잡고 있으면 생성이 끝나도 캐시(GPU 텐서)가 바로 풀리지 않는다

    def update(self, key_states, value_states, cache_kwargs=None):
        return self.c.put(self.idx, key_states, value_states)

    def lazy_initialization(self, key_states, value_states):
        pass

    def get_seq_length(self):                  # generate 가 시작할 때 한 번 묻는다. 지금까지 본 토큰 수(남은 수가 아니다)
        return self.c.seen

    def get_mask_sizes(self, cache_position):  # NAME 을 마스크 쪽에는 등록하지 않아 불리지 않는다
        return self.c.seen + cache_position.shape[0], 0

    def get_max_cache_shape(self):
        return -1


class PoolCache(Cache):
    """model.generate(..., past_key_values=PoolCache(...)) 로 넘긴다. 생성 하나에 하나씩 새로 만든다. 배치 1 전용.

    budget      캐시에 남길 토큰 수 상한(프롬프트 포함). None 이면 퇴출을 끈다(실제 4비트 저장만, uniform4 와 같은 값)
    evict_block 한 번에 버리는 수. 이만큼 버린 뒤 다음 퇴출까지 그만큼의 스텝 동안 카운트가 쌓인다
    phi, frac   희소도 -> 세는 비율 (n_low)
    layer       희소도를 재는 층
    shared      False(기본): 층마다 자기 어텐션으로 따로 세고 따로 버린다.  True: 층 평균 점수 하나로 세어 모든 층이 같은 토큰을 버린다
    """

    def __init__(self, n_layers, max_new, budget=1024, evict_block=128, phi=(0.10, 0.65), frac=(0.25, 0.05), layer=24,
                 shared=False):
        super().__init__(layers=[PoolLayer(self, i) for i in range(n_layers)])
        assert 0 <= layer < n_layers and evict_block >= G and phi[0] < phi[1] and all(0 <= f <= 1 for f in frac)
        self.max_new, self.budget, self.evict_block = max_new, budget, evict_block
        self.phi_range, self.frac, self.layer, self.shared = phi, frac, layer, shared
        self.fwd = self.seen = self.nb = self.hw = self.n_live = 0     # 끝난 forward 수, 본 토큰 수, 버퍼에 찬 수, 쓴 적 있는 칸 수, 풀에 산 토큰 수
        self.phi_log, self.frac_log, self.live_log, self.events, self.evicted = [], [], [], [], []
        self.meter = Meter()

    def start(self, k):                        # 프리필 때 한 번: 고정 크기로 전부 잡는다
        assert k.shape[0] == 1, "배치 1 전용"
        _, hkv, P, D = k.shape
        S = self.budget - P - G if self.budget else -(-self.max_new // G) * G      # 풀 칸 수
        if self.budget and S < 2 * self.evict_block:
            raise ValueError(f"예산 {self.budget} 이 작다: 프롬프트 {P} 와 버퍼 {G} 를 빼면 풀이 {S}칸인데 "
                             f"한 번에 버리는 수({self.evict_block})의 2배는 있어야 한다. --evict-block 을 낮출 것")

        def z(*shape, dtype=torch.uint8):
            return torch.zeros(len(self.layers), *shape, dtype=dtype, device=k.device)

        self.P, self.S = P, S
        self.pk, self.pv = z(hkv, P, D, dtype=k.dtype), z(hkv, P, D, dtype=k.dtype)    # 프롬프트 (원래 정밀도)
        self.bk, self.bv = z(hkv, G, D, dtype=k.dtype), z(hkv, G, D, dtype=k.dtype)    # 버퍼: 아직 양자화 안 한 최근 16개 이하
        self.ck, self.cv = z(S, hkv, D // 2), z(S, hkv, D // 2)                        # 칸마다 4비트 코드 (키, 값)
        self.vs = z(S, hkv, D // G)                                                    # 값 스케일 바이트
        self.pos = z(S, dtype=torch.int32) - 1                                         # 칸에 든 토큰의 위치. -1 = 빈칸
        self.gid = z(S, dtype=torch.int32)                                             # 칸이 속한 16토큰 묶음 번호
        self.count = z(S, dtype=torch.int32)                                           # 어텐션이 낮았던 횟수
        self.score = z(S, dtype=torch.float32)                                         # 이번 스텝에 받은 어텐션
        self.ks, self.gn = z(0, hkv, D), z(0, dtype=torch.int32)                       # 묶음마다: 키 스케일 바이트, 산 토큰 수
        self.kg, self.vg = z(0, dtype=torch.float32), z(0, dtype=torch.float32)        # 묶음마다: 키·값의 glob
        self.grow()

    def grow(self):                            # 묶음 표를 늘린다. 토큰 단위로 버리면 묶음이 듬성듬성 남아 표가 더 필요해진다
        def more(t):
            return torch.cat([t, t.new_zeros(t.shape[0], self.S // G + 1, *t.shape[2:])], 1)

        self.ks, self.gn, self.kg, self.vg = more(self.ks), more(self.gn), more(self.kg), more(self.vg)

    def put(self, l, k, v):                   # 층 l 에 새 토큰이 왔다 (이름이 update 면 Cache.update 를 덮어쓴다)
        if self.fwd == 0:                      # 프리필: 프롬프트 전체가 한 번에 온다
            if l == 0:
                self.start(k)
            self.pk[l], self.pv[l] = k[0], v[0]
            return k, v
        assert k.shape[2] == 1
        self.bk[l, :, self.nb], self.bv[l, :, self.nb] = k[0, :, 0], v[0, :, 0]
        return self.dense(l)

    def dense(self, l):
        """층 l 의 어텐션 입력 (1, Hkv, P + hw + 버퍼, D): [프롬프트 | 풀 칸 0..hw-1 을 푼 것(빈칸 포함) | 버퍼]."""
        hw, nb = self.hw, self.nb + 1
        gid = self.gid[l, :hw].long()
        k = grid(self.ck[l, :hw]) * scale(self.ks[l], self.kg[l][:, None, None])[gid]
        v = grid(self.cv[l, :hw]).unflatten(-1, (-1, G)) * scale(self.vs[l, :hw], self.vg[l][gid][:, None, None])[..., None]

        def cat(p, x, b):
            return torch.cat([p, x.to(p.dtype).transpose(0, 1), b[:, :nb]], 1)[None]

        return cat(self.pk[l], k, self.bk[l]), cat(self.pv[l], v.flatten(-2), self.bv[l])

    def sparsity(self, q, key, scaling):
        """thinkv.press.phi_win256_mid 와 같은 값: 캐시를 위치 순으로 늘어놓았을 때 최근 256칸에서 맨 앞 4칸과 마지막 8칸을 뺀 창.
        여기서는 칸 순서가 위치 순서가 아니라, 창에 드는 칸을 직접 고른다. 순번 = 위치 순으로 센 번호, key = [프롬프트 | 풀 | 버퍼]."""
        P, n, hw, dev = self.P, self.n_live, self.hw, q.device
        g = P + n + self.nb                                        # 지금 토큰의 순번
        lo, hi = max(4, g - 255), g - 8
        if hi < lo:
            return torch.full((), float("nan"), device=dev)
        idx = [torch.arange(lo, max(lo, min(hi, P - 1) + 1), device=dev)]                 # 프롬프트: 순번 = 칸 번호
        a, b = max(lo, P), min(hi, P + n - 1)
        if b >= a:                                                                        # 풀: 순번 a..b = 최근 순으로 (P+n-1-b)..(P+n-1-a) 번째
            idx.append(P + self.pos[self.layer, :hw].topk(P + n - a).indices[P + n - 1 - b:].flip(0))   # 위치 순으로 뒤집는다: 더하는 순서까지 기존 함수와 같게
        s = max(lo, P + n)
        idx.append(torch.arange(s, max(s, hi + 1), device=dev) - n + hw)                  # 버퍼
        k = key[0][:, torch.cat(idx)]
        s = (q[0, :, 0].view(k.shape[0], -1, q.shape[-1]) @ k.transpose(-1, -2)) * scaling
        row = s.float().amax(1).softmax(-1).mean(0)                # 논문 식 3 (묶음 안 최댓값) -> 식 4 (softmax) -> KV 헤드 평균
        return (row < 0.01 * row.amax()).float().mean()

    def end_forward(self):                     # 마지막 층의 어텐션이 끝난 뒤
        self.fwd += 1
        if self.fwd == 1:
            self.seen = self.P
            return
        self.seen += 1
        phi = float(self.phi)
        k = n_low(phi, self.n_live, self.phi_range, self.frac) if self.budget else 0
        if k:                                  # ① 어텐션이 가장 낮은 k개의 카운트 +1 (층마다 따로 고른다)
            with self.meter("count"):
                pos = self.pos[:, :self.hw]
                order = pos.argsort(dim=1)     # 점수가 같으면 오래된 토큰부터 세도록, 먼저 위치 순으로 놓고 안정 정렬한다
                sc = self.score[:, :self.hw]
                if self.shared:                # 층 평균 하나로: 칸 배치가 모든 층에서 같으므로 칸끼리 평균하면 토큰끼리 평균이다
                    sc = sc.mean(0, keepdim=True).expand_as(sc)
                sc = sc.masked_fill(pos < 0, float("inf")).gather(1, order)
                low = order.gather(1, sc.argsort(dim=1, stable=True)[:, :k])
                self.count[:, :self.hw].scatter_add_(1, low, torch.ones_like(low, dtype=torch.int32))
        self.phi_log.append(phi)
        self.frac_log.append(k / max(self.n_live, 1))
        self.nb += 1
        if self.nb == G:                       # ② 버퍼가 찼다
            self.flush()
        self.live_log.append(self.P + self.n_live + self.nb)

    def evict(self):
        n = min(self.evict_block, self.n_live)
        with self.meter("pick"):
            key = (self.count.long() * M + (M - 1 - self.pos)).masked_fill(self.pos < 0, -1)   # 많이 세어진 것부터, 같으면 오래된 것부터
            out = key.topk(n).indices                                                          # (층, n) 층마다 따로
        pos, cnt = self.pos.gather(1, out), self.count.gather(1, out).float()
        age = (self.seen - pos).float()
        self.events.append(dict(step=self.fwd - 1, n=n, count_mean=round(cnt.mean().item(), 2), count_min=int(cnt.min()),
                                age_mean=round(age.mean().item(), 1), age_min=int(age.min()),
                                groups=int((self.gn > 0).sum(1).max())))
        self.evicted.append(pos.cpu())
        self.gn.scatter_add_(1, self.gid.gather(1, out).long(), -torch.ones_like(out, dtype=torch.int32))
        self.pos.scatter_(1, out, -1)          # 빈칸 표시만 한다. 아무것도 옮기지 않는다
        self.count.zero_()
        self.n_live -= n

    def flush(self):
        if self.S - self.n_live < G:
            self.evict()
        ar = torch.arange(len(self.layers), device=self.pos.device)
        rows = ar[:, None]
        slots = (self.pos < 0).int().argsort(dim=1, descending=True, stable=True)[:, :G]   # 층마다 번호가 낮은 빈칸부터 16개
        if not bool((self.gn == 0).any(1).all()):
            self.grow()
        g = (self.gn == 0).int().argmax(1)                                             # 층마다 비어 있는 첫 묶음
        ck, ks, kg = encode(self.bk, -2)
        cv, vs, vg = encode(self.bv, -1)
        self.ck[rows, slots], self.cv[rows, slots], self.vs[rows, slots] = ck.transpose(1, 2), cv.transpose(1, 2), vs.transpose(1, 2)
        self.ks[ar, g], self.kg[ar, g], self.vg[ar, g], self.gn[ar, g] = ks, kg, vg, G
        self.gid[rows, slots] = g[:, None].int()
        self.pos[rows, slots] = torch.arange(self.seen - G, self.seen, dtype=torch.int32, device=self.pos.device)
        self.hw = max(self.hw, int(slots.max()) + 1)
        self.n_live += G
        self.nb = 0

    def nbytes(self):                          # 이 캐시가 실제로 잡고 있는 바이트 (프롬프트·버퍼·풀·표 전부)
        return sum(t.numel() * t.element_size() for t in vars(self).values() if torch.is_tensor(t))

    def summary(self):
        live, phi = self.live_log, [x for x in self.phi_log if x == x]
        groups = (self.gn > 0).sum(1).float().mean().item()
        row = self.ks[0, 0].numel() + 8                            # 묶음 하나의 키 스케일 줄 + glob 둘
        return dict(cache_len=self.P + self.n_live + self.nb, mean_cache_len=sum(live) / max(len(live), 1),
                    max_cache_len=max(live, default=self.P), avg_bits=4.0, n_evictions=len(self.events),
                    n_evicted_tokens=sum(e["n"] for e in self.events), phi_mean=sum(phi) / max(len(phi), 1),
                    low_frac_mean=sum(self.frac_log) / max(len(self.frac_log), 1),
                    phi_mean_128=[round(sum(b) / len(b), 4) for i in range(0, len(phi), 128) for b in [phi[i:i + 128]]],
                    kv_alloc_mib=self.nbytes() / 2**20, pool_slots=self.S, group_rows=self.gn.shape[1],
                    kv_full_mib=self.seen * 2 * self.pk[:, :, 0].numel() * self.pk.element_size() / 2**20,   # 압축 없이 다 들고 있었다면
                    key_scale_bytes_per_token=groups * row / max(self.n_live, 1), events=self.events,
                    select_bytes={k: t.numel() * t.element_size() for k, t in (("count", self.count), ("score", self.score))},
                    **self.meter.fields())    # 고르는 데만 쓰는 것: 칸마다 카운트와 이번 스텝 점수. 시간은 score·sparsity·count·pick 구간


@contextmanager
def use(cache):
    global ACTIVE
    ACTIVE = cache
    try:
        yield cache
    finally:
        ACTIVE = None


# ------------------------------------------------------------------------------------------ 어텐션
def attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
    """key/value 는 PoolCache.put 이 돌려준 것. 마스크는 여기서 만든다(NAME 을 마스크 쪽에 등록하지 않아 None 이 온다).
    인자 순서 주의: kvpress 는 import 될 때 그때까지 등록된 어텐션 함수를 감싸 dropout 을 여섯 번째 자리로 넘긴다."""
    c, l, n = ACTIVE, module.layer_idx, key.shape[2]
    neg = torch.finfo(query.dtype).min
    if c.fwd == 0:                             # 프리필: 뒤 토큰을 못 보게
        bias = torch.full((n, n), neg, dtype=query.dtype, device=query.device).triu(1)
    else:                                      # 디코드: 풀의 빈칸만 가린다
        bias = torch.zeros(n, dtype=query.dtype, device=query.device)
        bias[c.P:c.P + c.hw].masked_fill_(c.pos[l, :c.hw] < 0, neg)
    out, w = eager_attention_forward(module, query, key, value, bias, scaling=scaling, dropout=dropout)
    if c.fwd:
        with c.meter("score"):
            c.score[l, :c.hw] = w[0, :, 0, c.P:c.P + c.hw].float().mean(0)  # 칸마다 받은 어텐션, 헤드 평균
        if l == c.layer:
            with c.meter("sparsity"):
                c.phi = c.sparsity(query, key, scaling)
    if l == len(c.layers) - 1:
        c.end_forward()
    return out, w


AttentionInterface.register(NAME, attention)
