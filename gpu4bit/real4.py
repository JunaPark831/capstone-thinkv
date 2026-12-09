"""정확도 실험(run_e4.py)에서 KV를 GPU에 진짜 2·4비트로 저장하고 Triton 커널로 어텐션을 계산한다.

press 자리에 넣는다: with Real4(max_tokens, budget=.., labels=.., retain=..)(model): model.generate(..., past_key_values=press.make_cache())
HF 캐시는 길이만 센다(CountLayer). KV는 엔진(ondevice.ventuno_cache.Engine)만 갖고 있으므로, GPU 메모리에 16비트 사본이 남지 않는다.
"""
from contextlib import contextmanager

from transformers.cache_utils import Cache, DynamicLayer

from ondevice.ventuno_cache import Engine, attach
from ondevice.ventuno_quant import G


class CountLayer(DynamicLayer):
    """KV를 쌓지 않고 길이만 센다. 어텐션에는 이번에 들어온 K·V만 넘긴다(엔진이 그중 이번 토큰만 쓴다)."""

    def lazy_initialization(self, key_states, value_states):
        super().lazy_initialization(key_states, value_states)
        self.keys, self.values = key_states[..., :0, :], value_states[..., :0, :]   # [B, H, 0, D]: baseline의 cache_len 읽기용
        self.n = 0

    def update(self, key_states, value_states, cache_kwargs=None):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        self.n += key_states.shape[-2]
        return key_states, value_states

    def get_seq_length(self):
        return getattr(self, "n", 0)


class Real4:
    """ThinKVPress(quant="tbq")와 같은 퇴출 계획 + 진짜 저장. run_e4.log_summary가 읽는 last_log·quant·tau를 맞춰 둔다."""

    quant, tau = "tbq", 128

    def __init__(self, max_tokens, **plan):
        self.max_tokens, self.plan = max_tokens, plan
        self.budget = plan.get("budget")
        self.retain = plan.get("retain")
        self.engine, self.last_log = None, None

    def make_cache(self):
        return Cache(layer_class_to_replicate=CountLayer)

    @contextmanager
    def __call__(self, model):
        self.engine = Engine.from_config(model.config, model.dtype, self.max_tokens, attn="triton",
                                         device=model.device, tau=self.tau, **self.plan)
        prev = model.config._attn_implementation
        attach(model, self.engine)
        try:
            yield
        finally:
            self.last_log = self.engine.plan.log
            model.set_attn_implementation(prev)

    def stats(self):
        """생성이 끝난 뒤 엔진이 실제로 쓰는 바이트. 모든 층 합."""
        alloc = live = full = 0
        for L in self.engine.layers:
            hkv, P, d = L.pk.shape
            tok = hkv * d * L.pk.element_size() * 2                       # 16비트 토큰 하나의 K+V
            live += (P + L.nb) * tok
            full += (P + self.engine.t) * tok                             # 같은 길이를 무압축으로 갖고 있었다면
            alloc += sum(t.numel() * t.element_size() for t in (L.pk, L.pv, L.bk, L.bv))
            for p in L.pools.values():
                alloc += sum(t.numel() * t.element_size() for t in (p.k, p.v, p.vs, p.ks, p.kg, p.vg, p.gid))
                n = int(p.bt.live_mask.sum())
                live += n * (hkv * (2 * p.k.shape[2] + d // G) + 4)          # 코드(K+V) + 값 스케일 + 묶음 번호
                live += sum(c > 0 for c in p.live) * (hkv * d + 8)           # 쓰이는 키 스케일 행 + glob 두 개
        return {"cache_len": len(self.engine.layers[0]), "kv_bytes_live": live, "kv_bytes_alloc": alloc,
                "kv_bytes_fullkv_same_len": full}
