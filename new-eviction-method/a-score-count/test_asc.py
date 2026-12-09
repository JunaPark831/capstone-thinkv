"""a-score-count 검사. 진짜 모델은 올리지 않는다(무작위 가중치의 아주 작은 Llama를 CPU에서, 몇 초).
사용: .venv-kvpress/bin/python -m pytest new-eviction-method/a-score-count/test_asc.py -q

핵심은 run_ref: 같은 방법을 가장 단순하게(위치 순으로 늘어선 캐시 + 가짜 양자화 + 골라내어 줄이기) 다시 짠 것이다.
칸 풀·실제 4비트 저장·빈칸 덮어쓰기로 돌린 결과가 이것과 같은 토큰, 같은 퇴출 대상을 내야 한다.

두 구현을 끝까지 맞춰 보는 검사는 float64 로 한다(exact 참고). 칸 순서가 위치 순서와 달라지면 더하는 순서가 바뀌어
float32 에서는 0.000002 쯤 다르고, 그 차이가 양자화 경계에 걸친 값을 드물게 다른 칸으로 보낸다(2026-12-03 실측: 760스텝 중 한 번).
"""
import copy
import json
import sys
import weakref
from pathlib import Path

import pytest
import torch
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asc  # noqa: E402  (레포 루트를 경로에 넣는다)
import thinkv.press as tp  # noqa: E402  eager_sparsity 어텐션 등록
from thinkv.press import ThinKVPress  # noqa: E402
from thinkv.quant import fq_nvfp4  # noqa: E402

P, LAYER, G = 20, 1, 16
PHI = (0.02, 0.30)          # 작은 무작위 모델의 희소도 범위에 맞춘 것. 세는 비율이 스텝마다 달라지게 하려고


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=128, hidden_size=256, intermediate_size=256, num_hidden_layers=3, num_attention_heads=8,
                      num_key_value_heads=2, max_position_embeddings=2048, initializer_range=0.1, pad_token_id=None,
                      eos_token_id=None, attn_implementation=asc.NAME)       # 진짜 모델처럼 KV 헤드 하나에 쿼리 헤드 4개, 헤드 차원 32
    # pad_token_id 를 주면 그 토큰의 임베딩이 0이 되고, 그 토큰이 입력인 스텝은 어텐션이 완전히 고르게 퍼져 모든 점수가 동점이 된다
    return LlamaForCausalLM(cfg).double().eval()


@pytest.fixture
def exact(monkeypatch):
    """모델 코드는 어텐션 softmax 를 float32 로 고정해 계산한다. 검사에서는 모델과 같은 float64 로 계산하게 한다."""
    softmax = torch.nn.functional.softmax
    monkeypatch.setattr(torch.nn.functional, "softmax", lambda x, dim=None, dtype=None, **kw: softmax(x, dim=dim))


def prompt():
    return torch.randint(3, 128, (1, P), generator=torch.Generator().manual_seed(123))


def gen(model, impl, cache, n, sample):
    model.set_attn_implementation(impl)
    torch.manual_seed(1)
    kw = dict(do_sample=True, temperature=0.6, top_p=0.95) if sample else dict(do_sample=False)
    ids = prompt()
    out = model.generate(ids, attention_mask=torch.ones_like(ids), past_key_values=cache, max_new_tokens=n,
                         return_dict_in_generate=True, output_logits=True, **kw)
    return out.sequences[0, P:], torch.stack(out.logits)[:, 0]


def run_pool(model, n, sample=False, **cfg):
    cache = asc.PoolCache(model.config.num_hidden_layers, n, layer=LAYER, **cfg)
    with asc.use(cache):
        return (*gen(model, asc.NAME, cache, n, sample), cache)


def run_ref(model, n, sample, budget, evict_block, phi, frac=(0.25, 0.05), shared=False):
    L = model.config.num_hidden_layers
    st = dict(fwd=0, nb=0, pos=[[] for _ in range(L)], count=[[] for _ in range(L)], score=[None] * L, evicted=[], events=[])
    cache = DynamicCache(config=model.config)
    tp.MEASURE_LAYER = LAYER
    tp.PHI.clear()

    def hook(module, args, kwargs, out):
        l = module.layer_idx
        if st["fwd"]:                                                       # 디코드: 양자화된 출력 토큰이 받은 어텐션
            st["score"][l] = out[1][0, :, 0, P:P + len(st["pos"][l])].float().mean(0)
        if l < L - 1:
            return
        st["fwd"] += 1
        t = st["fwd"] - 1                                                   # 디코드 스텝, 1부터
        if t == 0:
            return
        nq = len(st["pos"][0])
        k = asc.n_low(tp.PHI[-1].item(), nq, phi, frac)
        score = [torch.stack(st["score"]).mean(0)] * L if shared else st["score"]
        for i in range(L):                                                  # 점수가 낮은 k개, 같으면 오래된 것부터
            for j in sorted(range(nq), key=lambda j: (score[i][j].item(), st["pos"][i][j]))[:k]:
                st["count"][i][j] += 1
        st["nb"] += 1
        if st["nb"] < G:
            return
        if budget - P - G - nq < G:                                         # 빈자리가 16개 미만
            ev, cnt = [], []
            for i, lay in enumerate(cache.layers):
                order = sorted(range(nq), key=lambda j: (-st["count"][i][j], st["pos"][i][j]))[:min(evict_block, nq)]
                keep = [j for j in range(nq) if j not in order]
                idx = torch.tensor([*range(P), *(P + j for j in keep), *range(P + nq, P + nq + G)])
                lay.keys, lay.values = lay.keys[:, :, idx], lay.values[:, :, idx]
                ev.append(sorted(st["pos"][i][j] for j in order))
                cnt += [st["count"][i][j] for j in order]
                st["pos"][i], st["count"][i] = [st["pos"][i][j] for j in keep], [0] * len(keep)
            st["evicted"].append(ev)
            st["events"].append((t, min(cnt), P + t - max(map(max, ev))))   # 스텝, 버린 것 중 가장 적게 세어진 횟수, 가장 어린 나이
        for i, lay in enumerate(cache.layers):
            lay.keys[..., -G:, :] = fq_nvfp4(lay.keys[..., -G:, :], -2)
            lay.values[..., -G:, :] = fq_nvfp4(lay.values[..., -G:, :], -1)
            st["pos"][i] += range(P + t - G, P + t)
            st["count"][i] += [0] * G
        st["nb"] = 0

    hooks = [dl.self_attn.register_forward_hook(hook, with_kwargs=True) for dl in model.model.layers]
    try:
        toks, logits = gen(model, "eager_sparsity", cache, n, sample)
    finally:
        for h in hooks:
            h.remove()
    return toks, logits, cache, st, [x.item() for x in tp.PHI]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_stored_4bit_codes_decode_to_the_same_bits_as_fake_quant(dtype):
    torch.manual_seed(0)
    x = (torch.randn(3, 8, 16, 128) * torch.rand(3, 8, 1, 128) * 5).to(dtype)
    x[0, 0, :, :3] = 0                                   # 전부 0인 채널
    x[1, 2, 5] = 0                                       # 전부 0인 토큰
    x[2] *= 1e-3                                         # 값이 작은 층: glob 이 층마다 따로여야 맞는다
    for axis in (-2, -1):
        got = asc.roundtrip(x, axis)
        for l in range(3):
            assert torch.equal(got[l:l + 1], fq_nvfp4(x[l:l + 1], axis)), (axis, l)
    packed = asc.encode(x, -2)[0]
    assert packed.dtype == torch.uint8 and packed.shape == (3, 8, 16, 64)            # 값 하나에 4비트


def test_fraction_counted_goes_down_as_sparsity_goes_up():
    assert asc.n_low(0.05, 1000) == asc.n_low(0.10, 1000) == 250                     # 희소도 낮음: 25%
    assert asc.n_low(0.65, 1000) == asc.n_low(0.90, 1000) == 50                      # 희소도 높음: 5%
    assert asc.n_low(0.375, 1000) == 150                                             # 가운데
    assert asc.n_low(float("nan"), 1000) == 0
    assert [asc.n_low(x, 200, (0.1, 0.3), (0.5, 0.1)) for x in (0.0, 0.2, 0.9)] == [100, 60, 20]   # 범위와 비율을 바꿔도


def test_without_eviction_it_equals_the_existing_uniform4_setting(model, exact):
    n = 150
    with ThinKVPress(quant="nvfp4_all", budget=None, labels="periodic")(model):
        toks, logits = gen(model, "eager_sparsity", DynamicCache(config=model.config), n, False)
    got_toks, got_logits, cache = run_pool(model, n, budget=None)
    assert torch.equal(toks, got_toks)
    assert torch.allclose(logits, got_logits, atol=1e-9)
    assert cache.n_live == 144 and not cache.events and cache.summary()["cache_len"] == P + n - 1


@pytest.mark.parametrize("pool,block,n,sample,shared,frac", [
    (96, 32, 420, False, False, (0.25, 0.05)),
    (100, 24, 420, True, False, (0.03, 0.01)),     # 진짜 실행처럼 샘플링, 칸 수와 버리는 수가 16의 배수가 아님, 거의 안 세어 카운트 0인 토큰까지 버림
    (320, 64, 1100, False, False, (0.25, 0.05)),   # 풀이 희소도 창(256칸)보다 크다: 창에 드는 칸을 최근 순으로 골라야 한다
    (96, 32, 420, False, True, (0.05, 0.25)),      # 모든 층이 같은 토큰을 버리는 방식, 비율의 방향을 뒤집음
])
def test_pool_with_slot_reuse_equals_the_simple_reference(model, exact, pool, block, n, sample, shared, frac):
    budget = P + G + pool
    toks, logits, ref, st, phis = run_ref(model, n, sample, budget, block, PHI, frac, shared)
    got_toks, got_logits, c = run_pool(model, n, sample, budget=budget, evict_block=block, phi=PHI, frac=frac, shared=shared)
    assert torch.equal(toks, got_toks)
    assert torch.allclose(logits, got_logits, atol=1e-9)
    assert c.phi_log == pytest.approx(phis, abs=1e-9, nan_ok=True)                   # 희소도: 기존 함수와 같은 값

    assert len(c.events) >= 6                                                        # 퇴출이 여러 번
    assert [(e["step"], e["count_min"], e["age_min"]) for e in c.events] == st["events"]   # 같은 스텝에, 기록한 숫자도 같다
    if max(frac) < 0.1:
        assert min(e["count_min"] for e in c.events) == 0                            # 이 줄의 목적: 한 번도 안 세어진 토큰까지 버리는 경우
    for got, want in zip(c.evicted, st["evicted"]):
        assert [sorted(row) for row in got.tolist()] == want                         # 층마다 같은 토큰을 버렸다
    assert any(w[0] != w[2] for w in st["evicted"]) != shared                        # 층마다 버린 토큰이 다르다 (shared 면 같다)
    assert min(min(row) for w in st["evicted"] for row in w) >= P                    # 프롬프트는 안 버린다

    assert max(c.live_log) <= budget and c.hw <= c.S == pool                         # 예산을 넘지 않고, 칸을 다시 썼다
    assert len(set(c.frac_log)) > 5                                                  # 세는 비율이 스텝마다 달랐다
    c.nb -= 1                                                                        # dense 는 스텝 도중(버퍼에 하나 더)을 가정한다
    for l, lay in enumerate(ref.layers):                                             # 남은 캐시 내용도 같다
        live = (c.pos[l, :c.hw] >= 0).nonzero()[:, 0]
        order = torch.cat([torch.arange(P), P + live[c.pos[l, live].argsort()], P + c.hw + torch.arange(c.nb + 1)])
        for got, want in zip(c.dense(l), (lay.keys, lay.values)):
            assert torch.allclose(got[:, :, order], want, atol=1e-9), l
        assert dict(zip(c.pos[l, live].tolist(), c.count[l, live].tolist())) == dict(zip(st["pos"][l], st["count"][l]))   # 남은 토큰과 토큰별 카운트
    assert int(c.count.sum()) > 0                                                    # (마지막 퇴출 뒤에 쌓인 카운트가 있다)


def test_in_bf16_it_matches_until_rounding_flips_a_token(model):
    """진짜 실행은 bf16 이다. 칸 순서가 위치 순서와 달라지면 더하는 순서가 바뀌어 반올림만큼 달라지고, 그 차이로 토큰이 갈릴 수 있다.
    칸을 다시 쓰기 전(첫 퇴출 112스텝까지)에는 비트까지 같고, 토큰이 갈리기 전까지는 반올림 수준이어야 한다."""
    m = copy.deepcopy(model).to(torch.bfloat16)
    n, budget, block = 420, P + G + 96, 32
    toks, logits, _, st, _ = run_ref(m, n, False, budget, block, PHI)
    got_toks, got_logits, c = run_pool(m, n, budget=budget, evict_block=block, phi=PHI)
    same = int((toks == got_toks).int().cumprod(0).sum())                            # 처음 갈리기 전까지의 토큰 수
    assert same > 112 and torch.equal(logits[:112], got_logits[:112])
    assert (logits[:same].float() - got_logits[:same].float()).abs().max() < 0.25
    assert [e["step"] for e in c.events] == [112 + 32 * i for i in range(10)]
    assert [sorted(row) for row in c.evicted[0].tolist()] == st["evicted"][0]
    assert max(c.live_log) <= budget


def test_memory_is_fixed_and_small(model):
    n, budget = 420, P + G + 96
    c = run_pool(model, n, budget=budget, evict_block=32, phi=PHI)[2]
    s = json.loads(json.dumps(c.summary()))                                           # 결과 한 줄로 저장할 수 있다
    L, H, D, S = 3, 2, 32, 96                                                         # 층, KV 헤드, 헤드 차원, 풀 칸 수
    keep = 2 * L * H * (P + G) * D * 8                                                # 프롬프트와 버퍼: 키·값을 원래 정밀도(여기서는 float64)로
    pool = L * S * (H * (D // 2 + D // 2 + D // G) + 16)                              # 칸마다: 키 코드 + 값 코드 + 값 스케일, 위치·묶음·카운트·점수
    table = L * c.gn.shape[1] * (H * D + 12)                                          # 묶음 줄마다: 키 스케일, 산 토큰 수와 glob 둘
    assert c.nbytes() == keep + pool + table + 4 == s["kv_alloc_mib"] * 2**20         # 들고 있는 것은 이게 전부다 (+4: 희소도 값 하나)
    assert pool + table < L * S * 2 * H * D * 8 / 8                                   # 풀에 든 토큰은 float64 로 둘 때의 1/8 이하 (bf16 기준으로는 1/2 이하)
    assert s["kv_full_mib"] * 2**20 == L * 2 * (P + n - 1) * H * D * 8                # 압축 없이 다 들고 있었다면
    assert c.ck.shape == (L, S, H, D // 2) and c.ck.dtype == torch.uint8              # 칸 수는 처음 잡은 그대로, 값 하나에 4비트
    assert s["n_evicted_tokens"] == 32 * s["n_evictions"] and s["max_cache_len"] <= budget
    alive = weakref.ref(c)
    del c
    assert alive() is None                                                            # 생성이 끝나면 캐시가 바로 풀린다 (수거를 기다리지 않는다)


def test_budget_too_small_is_refused(model):
    with pytest.raises(ValueError):
        run_pool(model, 5, budget=P + G + 31, evict_block=16)


def test_selection_cost_is_recorded(model):
    n, S = 420, 96
    c = run_pool(model, n, budget=P + G + S, evict_block=32, phi=PHI)[2]
    s = json.loads(json.dumps(c.summary()))
    steps, L = n - 1, 3
    assert s["select_calls"]["score"] == steps * L and s["select_calls"]["sparsity"] == steps     # 층마다, 스텝마다
    assert s["select_calls"]["pick"] == s["n_evictions"] > 0 and 0 < s["select_calls"]["count"] <= steps
    assert all(v > 0 for v in s["select_s"].values()) and set(s["select_s"]) == {"score", "sparsity", "count", "pick"}
    assert s["select_bytes"] == {"count": L * S * 4, "score": L * S * 4}                          # 고르려고 들고 있는 것: 칸마다 8바이트


def test_thinkv_cost_wrapper_keeps_tokens_and_records(model, monkeypatch):
    import run_thinkv      # 먼저: thinkv/eval 을 경로에 넣는다
    import run_e4
    for obj, name in ((tp, "phi_win256_mid"), (tp, "select_representative_tokens"), (ThinKVPress, "plan_step"), (run_e4, "baseline")):
        monkeypatch.setattr(obj, name, getattr(obj, name))        # 검사가 끝나면 원래 함수로 되돌린다

    def go():
        with ThinKVPress(quant=None, budget=P + 64, layer=LAYER, tau=32, retain=(16, 8, 4))(model):
            return gen(model, "eager_sparsity", DynamicCache(config=model.config), 200, True)[0]

    before = go()
    run_thinkv.install()
    run_thinkv.METER.clear()
    assert torch.equal(before, go())                              # 재는 것이 생성을 바꾸지 않는다
    f = run_thinkv.METER.fields()
    assert f["select_calls"]["sparsity"] == f["select_calls"]["plan"] == 199 and f["select_calls"]["pick"] > 0
    assert all(v > 0 for v in f["select_s"].values())
