"""구간 단위 여러 층 판정 네 설정을 진짜 2·4비트 저장으로 돌린다 (엔진은 real_combo.py). 가짜 양자화로는 돌리지 않는다.
(2026-12-06 사용자: "8층투표랑 2층판정도 실제 2 4비트로 묶어서 저장하게 해", "앞으로 가짜양자화는 절대 하지마")
run_calib.py 는 고치지 않고 감싼다 (대기열이 그 파일을 문제마다 다시 읽는 동안에는 손대지 않는다).

  fullkv                 무압축: 압축 없음. run_calib.py 로 돌리는 것과 계산이 같고, 512토큰마다 진행 줄만 더 찍는다 (--no-decode-mask 와 같이 쓴다)
  thinkv_vote8           8층 투표: 구간(연속한 128토큰)마다 여덟 측정 층의 투표, 모든 층이 같은 유형. 줄일 때 K-평균 대표
  thinkv_max_30_top5_7   2층 판정: 7번·30번 층, 둘 다 전환일 때만 전환. 줄일 때 K-평균 대표
  thinkv_cumvote31       투표 방식만 바꾼다. 층 l 의 유형 = 0번 ~ l번 층의 투표 (l+1표). 31번 층은 0 ~ 30번의 31표 (사용자: "30번층까지해서 총 31표").
                         층마다 유형이 달라 구간 상태·퇴출도 층마다 따로다. 층마다 재는 창·기준·문턱은 LAYERS
                         (캘리브레이션에서 그 층의 3봉이 가장 많이 나온 조합. 8층 투표의 여덟 층은 같은 값).
  thinkv_vote8_chunk4    8층 투표 + 이웃 조각: 유형·구간은 8층 투표 그대로, 줄일 때 K-평균 대신 연속한 4토큰 조각을
                         조각 점수(남은 토큰 점수의 합)가 높은 것부터 통째로 남긴다. 점수는 층마다 자기 어텐션 (real_combo 머리말).

  python new-eviction-method/sparsity-ref/vote_variants.py --settings thinkv_vote8 --real4 --budget 3000 \
      --retain 91,64,45,32,23,16,11,8 --max-new 131072 --seeds 0 --limit 20 --ids aime2024/84 --out new-eviction-method/sparsity-ref/run_test10
  python new-eviction-method/sparsity-ref/vote_variants.py --check                      (모델 없이)
  python new-eviction-method/sparsity-ref/vote_variants.py --check-e2e [--device mps]   (작은 무작위 모델로 실제 실행 길. mps 면 Mac 실행과 같은 나눔)
Mac 은 모델이 GPU(mps), KV·어텐션은 CPU 다.
"""
import os
import sys
from time import perf_counter, strftime

import torch
from transformers import AttentionInterface

import run_calib as rc                         # run_e4 를 감싸 둔 것 (COMBOS·classify·combine·log_summary)
import run_e4
from real_combo import GROUP, ComboPlan, RealCombo, phi_dense

LAYERS = {   # 층: (기준, (문턱 둘), 창, 3봉이 나온 캘리브레이션 문제 수). sweep_bw.csv·sweep_win512.csv 에서 뽑았다 (--check 가 다시 계산해 견준다)
    0: ("max", (0.1435, 0.2328), 256, 6), 1: ("top5", (0.2262, 0.3695), 256, 4), 2: ("max", (0.2965, 0.4207), 512, 8),
    3: ("top5", (0.3394, 0.479), 512, 7), 4: ("top5", (0.1513, 0.293), 256, 4), 5: ("top5", (0.2758, 0.4808), 256, 5),
    6: ("max", (0.3347, 0.4522), 256, 6), 7: ("top5", (0.3477, 0.4492), 256, 6), 8: ("top5", (0.288, 0.4012), 256, 6),
    9: ("max", (0.2981, 0.4577), 256, 7), 10: ("max", (0.3335, 0.5827), 256, 4), 11: ("max", (0.4744, 0.7154), 512, 5),
    12: ("max", (0.4583, 0.6425), 256, 6), 13: ("top5", (0.3563, 0.4874), 256, 8), 14: ("top5", (0.3767, 0.4936), 256, 7),
    15: ("max", (0.4012, 0.637), 512, 6), 16: ("max", (0.3406, 0.566), 256, 5), 17: ("max", (0.3005, 0.4987), 256, 6),
    18: ("top5", (0.2983, 0.4323), 256, 9), 19: ("top5", (0.3631, 0.5506), 512, 7), 20: ("top5", (0.2672, 0.3904), 256, 5),
    21: ("max", (0.243, 0.433), 256, 6), 22: ("top5", (0.2843, 0.4732), 512, 6), 23: ("max", (0.4247, 0.6084), 512, 7),
    24: ("max", (0.4883, 0.674), 512, 7), 25: ("max", (0.2052, 0.306), 256, 5), 26: ("top5", (0.3036, 0.5108), 512, 5),
    27: ("max", (0.2188, 0.4452), 256, 6), 28: ("max", (0.2425, 0.3942), 256, 4), 29: ("top5", (0.2827, 0.4372), 512, 6),
    30: ("max", (0.2549, 0.4685), 256, 8),
}
MAIN = 18                                      # 주 층 (창이 256 이어야 한다). 8층 투표와 같다
VOTE8, TWO, CUM, CHUNK = "thinkv_vote8", "thinkv_max_30_top5_7", "thinkv_cumvote31", "thinkv_vote8_chunk4"
REAL = (VOTE8, TWO, CUM, CHUNK)
FADE = 0.8                                     # 전환 구간이 닫힐 때 흔적에 곱하는 값 (사용자 결정 2026-12-06 새벽, 간섭설)
assert LAYERS[MAIN][2] == 256
rc.COMBOS[CUM] = (MAIN, LAYERS[MAIN][0], LAYERS[MAIN][1], [(L, ref, th, win) for L, (ref, th, win, _) in LAYERS.items() if L != MAIN])
rc.COMBOS[CHUNK] = rc.COMBOS[VOTE8]
for _n in (CUM, CHUNK):
    run_e4.SETTINGS[_n] = dict(run_e4.SETTINGS["thinkv"], layer=rc.COMBOS[_n][0], theta=rc.COMBOS[_n][2])

_make = rc.make_press


def real(name, max_tokens, budget, retain, seed=0, combo=None, **kw):
    return RealCombo(max_tokens, combo or rc.COMBOS[name], rc.classify, rc.combine, budget, retain, seed=seed,
                     cum=name == CUM, chunk=dict(fade=FADE) if name == CHUNK else None, **kw)


def make_press(name, *a, **kw):                # run_e4: make_press(name, seed, budget, retain, real4). real4 = 최대 생성 길이
    if name not in REAL:
        return _make(name, *a, **kw)
    seed, budget, retain, real4 = (list(a) + [None] * 4)[:4]
    real4 = real4 or kw.get("real4", 0)
    assert real4, f"{name}: 가짜 양자화로는 돌리지 않는다 (사용자 지시 2026-12-06). --real4 를 준다"
    cfg = run_e4.SETTINGS[name]
    return real(name, real4, budget or cfg["budget"], retain or (64, 32, 16, 8, 4), seed or 0)


run_e4.make_press = make_press
PROG = {"n": 0, "t0": 0.0, "last": 0.0}


def attn_progress(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    """무압축 실행용: 512토큰마다 로그에 진행 한 줄을 찍는다 (사용자 2026-12-07: "다 몇토큰 생성인지 보게끔 해"). 계산은 run_calib.attn_combo 그대로다."""
    if module.layer_idx == 0:
        now = perf_counter()
        if query.shape[2] > 1:                     # 프롬프트: 새 문제 시작
            PROG.update(n=0, t0=now, last=now)
        else:
            PROG["n"] += 1
            if PROG["n"] % 512 == 0:
                print(f"[진행] {PROG['n']}토큰 | 최근 512토큰: 토큰당 {(now - PROG['last']) / 512 * 1e3:.0f}ms | 캐시 {key.shape[2]} | "
                      f"시작 후 {(now - PROG['t0']) / 60:.1f}분 | {strftime('%H:%M')}", flush=True)
                PROG["last"] = now
    return rc.attn_combo(module, query, key, value, attention_mask, scaling, dropout=dropout, **kw)


def mask_off():
    """Mac GPU(mps) 누수 막기: 생성 스텝에는 어텐션 마스크를 만들지 않는다 (run_calib.py 의 --no-decode-mask 와 같다. 값은 같다). 무압축에 쓴다."""
    from transformers import AttentionMaskInterface
    from transformers.masking_utils import eager_mask
    AttentionMaskInterface.register("eager_sparsity", lambda cache_position, **kw: None if cache_position.shape[0] == 1 else eager_mask(cache_position=cache_position, **kw))


def check_table():
    import numpy as np
    import pandas as pd
    from collect_rows import HERE
    best = {}
    for w, csv in ((256, "sweep_bw.csv"), (512, "sweep_win512.csv")):
        d = pd.read_csv(HERE / csv, dtype={"problem": str, "valleys": str}).fillna("")
        c = d[d.n_peaks == 3].groupby(["method", "layer", "bw"]).size().rename("n").reset_index()
        for (m, L), g in c.groupby(["method", "layer"]):
            n = int(g.n.max())
            bws = sorted(g[g.n == n].bw)
            s = d[(d.method == m) & (d.layer == L) & (d.bw == bws[len(bws) // 2]) & (d.n_peaks == 3)]
            th = np.array([[float(x) for x in v.split()] for v in s.valleys]).mean(0)
            if int(L) not in best or n > best[int(L)][3]:
                best[int(L)] = ({"max1": "max", "top5": "top5"}[m], (round(float(th[0]), 4), round(float(th[1]), 4)), w, n)
    assert {L: best[L] for L in range(31)} == LAYERS
    v8 = rc.COMBOS[VOTE8]
    for L, ref, th, win in [(v8[0], v8[1], v8[2], 256)] + v8[3]:                 # 8층 투표의 여덟 층은 같은 값을 쓴다
        assert LAYERS[L][:3] == (ref, tuple(th), win), L
    print("check ok: 층별 문턱 표가 캘리브레이션 파일에서 다시 계산한 것과 같고, 8층 투표의 여덟 층과 같은 값이다")


def _vals(th, steps, seed):
    """층마다·스텝마다 R·E·T 를 고르게 뽑아 그 유형 범위의 값으로 준다 (균등 난수를 그대로 주면 문턱이 낮아 거의 모든 층이 T 가 된다)."""
    g = torch.Generator().manual_seed(seed)
    val = lambda t, x: {"E": t[0] / 2, "R": (t[0] + t[1]) / 2, "T": (t[1] + 1) / 2}[x]
    return {L: [val(t, "RET"[int(torch.randint(3, (1,), generator=g))]) for _ in range(steps)] for L, t in th.items()}


def check_plan(steps=400, prompt=5):
    """계획만 (모델·저장 없음): 진짜 저장 쪽 계획(ComboPlan)이 기존 press(run_calib.ComboPress, 정답지로만 쓴다)와 같은 유형·캐시 길이를 내는지."""
    small = dict(tau=16, budget=150, retain=(8, 4, 2))
    for name in (VOTE8, TWO):
        p = _make(name, 0)
        for k, v in small.items():
            setattr(p, k, v)
        th = {p.layer: p.theta, **{L: t for L, _, t, _ in rc.STATE["extras"]}}
        phi = _vals(th, steps, 1)
        rc._fake_run(p, {L: [torch.tensor(x) for x in v] for L, v in phi.items()}, 4, steps, prompt)
        each, main, cur = [], [], prompt
        plan = ComboPlan(each, main, rc.combine, None, **small)
        for t in range(1, steps + 1):
            if t > 1 and (t - 1) % 16 == 0:              # 엔진이 하는 일: 직전 스텝 값으로 층마다 라벨
                each.append("".join(rc.classify(phi[L][t - 2], x) for L, x in th.items()))
                main.append(phi[p.layer][t - 2])
            plan.step(t, cur + 1)
            cur = plan.log["cache_len"][-1]
        assert plan.log["labels"] == p.log["labels"] and plan.log["cache_len"] == p.log["cache_len"] and each == p.log["labels_each"], name
        assert [(s["type"], s["level"], s["len"]) for s in plan.segments] == [(s["type"], s["level"], s["len"]) for s in p.segments]
        assert set(plan.log["labels"]) >= ({"R", "E"} if name == TWO else set("RET")) and max(plan.log["cache_len"]) == 150, "유형이 섞이고 예산에도 닿아야 본 것이다"
        print(f"check ok: {name} 의 진짜 저장 쪽 계획이 기존 press 와 같은 유형·구간·캐시 길이를 낸다 ({steps}스텝, 유형 {''.join(plan.log['labels'][:24])}…)")


class _Cfg:                                    # 모델 없는 엔진 검사용 설정 (층 4개, KV 헤드 2개, 헤드 차원 64)
    num_hidden_layers, num_key_value_heads, num_attention_heads, hidden_size, head_dim = 4, 2, 4, 256, 64
    _attn_implementation = "x"


class _M:                                      # RealCombo 가 읽는 것만 가진 가짜 모델
    config, dtype, device = _Cfg, torch.float32, torch.device("cpu")

    def set_attn_implementation(self, x):
        pass


C4 = (2, "top5", LAYERS[18][1], [(L, LAYERS[M][0], LAYERS[M][1], LAYERS[M][2]) for L, M in ((0, 13), (1, 30), (3, 3))])   # 층 4개짜리 설정: 주 층 2번 + 0·1·3번 (기준·문턱·창은 8층 투표의 층에서 빌린다)


def _engine(name, steps=400, prompt=6, attn="fused", vals=None, seed=0):
    """모델 없이 엔진만 돌린다: 무작위 q·k·v 를 층마다 넣는다. vals 를 주면 희소도를 재는 대신 그 값을 쓴다 (유형을 고르게 섞으려고)."""
    import real_combo
    rb = real(name, steps, prompt + 94, (8, 4, 2), combo=C4, tau=16, attn=attn)     # 예산 100: 전환 때 줄이기와 예산 규칙이 둘 다 걸리는 크기
    hold, real_combo.attach = real_combo.attach, lambda model, engine: None      # 모델이 없으니 어텐션을 바꿔 끼우지 않는다
    outs = []
    try:
        with rb(_M()):
            E = rb.engine
            if vals:
                E.measure = lambda l, q, scaling: vals[l][E.t - 1]
            g = torch.Generator().manual_seed(seed)
            r = lambda *s: torch.randn(*s, generator=g)
            for l in range(4):
                E.prefill(l, r(2, prompt, 64), r(2, prompt, 64))
            for _ in range(steps):
                for l in range(4):
                    outs.append(E.attend(l, r(4, 64), r(2, 64), r(2, 64), 0.125))
    finally:
        real_combo.attach = hold
    return rb, torch.stack(outs)


def check_engine(steps=400):
    """엔진 (모델 없음, 층 4개): ① 융합 커널 출력이 풀어서 계산한 것과 같다 ② 희소도 함수가 run_calib 것과 같은 값이다
    ③ 캐시 길이가 계획과 맞고(엔진 안 assert) 실제 바이트가 무압축보다 작다 ④ cum: 층마다 0번 ~ 그 층의 투표 ⑤ chunk: 줄인 구간이 조각 통째로 남는다."""
    th = {C4[0]: C4[2], **{L: t for L, _, t, _ in C4[3]}}
    vals = _vals(th, steps, 2)
    a, oa = _engine(VOTE8, steps, attn="fused", vals=vals)         # ① 커널
    b, ob = _engine(VOTE8, steps, attn="torch", vals=vals)
    assert a.last_log["labels"] == b.last_log["labels"] and a.last_log["cache_len"] == b.last_log["cache_len"]
    err = (oa - ob).abs().max().item()
    assert err < 2e-4 * ob.abs().max().item(), err
    lg = a.last_log
    assert set(lg["labels"]) == set("RET") and max(lg["cache_len"]) == 100 and len(lg["labels_each"]) == len(lg["labels"]) - 1
    assert lg["labels"][1:] == [rc.combine(*x) for x in lg["labels_each"]]
    st = a.stats()                                                 # ③ 바이트·길이
    assert st["kv_bytes_live"] < 0.5 * st["kv_bytes_fullkv_same_len"] and st["kmeans"]["calls"] > 20 and st["cache_len"] == round(lg["cache_len"][-1])
    assert all(len(v) == st["cache_len"] - 6 for v in st["survivors"].values()), "살아남은 생성 토큰 수 = 캐시 길이 - 프롬프트"
    m, _ = _engine(VOTE8, 300, attn="fused")                       # ② 희소도 함수: 재는 길(값을 주지 않음)로 돌려 run_calib.FN 과 견준다
    E, g, n = m.engine, torch.Generator().manual_seed(9), 0
    for l, (ref, win) in m.fns.items():
        K = E.layers[l].dense()[0]
        for cut in (K.shape[1], 40, 20, 12):                       # 창이 짧은 경우(NaN 규칙)까지
            q = torch.randn(4, 64, generator=g)
            x, y = phi_dense(q, K[:, :cut], 0.125, ref, win), float(rc.FN[ref, win](q[None, :, None], K[None, :, :cut], 0.125))
            assert (x != x and y != y) or abs(x - y) < 1e-6, (l, ref, win, cut, x, y)
            n += 1
    assert set(E.vals) == set(m.fns) and any(v == v for v in E.vals.values())
    c, _ = _engine(CUM, steps, vals=vals)                          # ④ cum
    order = list(c.spec)
    assert set(c.last_log["bands"]) == {0, 1, 2, 3} and len({tuple(g["cache_len"]) for _, g in c.last_log["bands"].values()}) > 1
    for L, (nl, g) in c.last_log["bands"].items():
        voters = [order.index(k) for k in order if k <= L]
        assert nl == 1 and g["labels"] == ["R"] + [rc.combine(*(e[i] for i in voters)) for e in c.last_log["labels_each"]], L
    assert c.last_log["cache_len"][-1] == sum(g["cache_len"][-1] for _, g in c.last_log["bands"].values()) / 4
    d = rc.log_summary(c)
    assert d["band_layers"] == {0: 1, 1: 1, 2: 1, 3: 1} and len(d["cache_len_bands"]) == 4
    k, ok = _engine(CHUNK, steps, vals=vals)                       # ⑤ chunk
    assert k.last_log["labels"] == a.last_log["labels"] and k.last_log["cache_len"] == a.last_log["cache_len"], "유형·구간·캐시 길이는 8층 투표와 같아야 한다"
    assert (ok[:4 * 16] - oa[:4 * 16]).abs().max() < 1e-5, "첫 퇴출 전까지는 출력도 같다"
    E, plan = k.engine, k.engine.plans[0]
    whole = part = 0
    for L in E.layers:
        for i, s in enumerate(plan.segments):
            if not s["closed"]:
                continue
            pool, seg = L.segs[i]
            grp = L.grp[pool.kind][torch.tensor(seg.slots, dtype=torch.long)].tolist()
            cnt = sorted(grp.count(x) for x in set(grp))
            assert len(grp) == s["len"]
            if s["level"] < 3:                                     # 16 · 8 · 4: 4의 배수라 조각이 통째로
                assert cnt == [GROUP] * (s["len"] // GROUP), (i, s, cnt)
                whole += s["level"] > 0
            else:                                                  # 2: 한 조각의 일부
                assert len(cnt) == 1, (i, s, cnt)
                part += 1
        assert bool((L.S["nvfp4"] <= L.E["nvfp4"] + 1e-6).all()) and float(L.E["nvfp4"].max()) > 1
    sk = k.stats()
    nT = sum(s["type"] == "T" and s["closed"] for s in plan.segments)
    assert whole > 10 and part > 10 and nT > 2 and sk["chunk"]["picks"] > 50 and sk["kmeans"]["calls"] == 0 and sk["select"] == "chunk4"
    print(f"check ok: 진짜 저장 엔진 (층 4개, {steps}스텝). 융합 커널 = 풀어서 계산 (차 {err:.1e}), 희소도 함수 = run_calib ({n}가지), "
          f"실제 KV 가 무압축의 {st['kv_bytes_live'] / st['kv_bytes_fullkv_same_len']:.0%}, K-평균 {st['kmeans']['calls']}번 | "
          f"cum: 층마다 그 층 이하의 투표, 끝 캐시 {sorted(d['cache_len_bands'].values())} | "
          f"chunk: 계획은 8층 투표와 같고 조각 통째 {whole}구간·일부 {part}구간, 고르기 {sk['chunk']['picks']}번, 전환 {nT}번")


def check_e2e(n=400, device="cpu"):
    """작은 무작위 Llama(32층)로 실제 실행 길을 끝까지 지나가 본다 (8B 모델은 올리지 않는다).
    cpu 면 진짜 저장(풀어서 PyTorch 로 어텐션)이 기존 press(가짜 양자화, 정답지로만 쓴다)와 같은 글·유형·캐시 길이를 내는지도 본다."""
    import json
    from dataclasses import replace
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
    tok = AutoTokenizer.from_pretrained(rc.MODEL)
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=128, intermediate_size=256, num_hidden_layers=32, num_attention_heads=2, num_key_value_heads=1,
                      max_position_embeddings=8192, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
    model = LlamaForCausalLM(cfg).to(torch.bfloat16).to(device).eval()
    for m in model.modules():
        if hasattr(m, "q_proj"):
            m.q_proj.weight.data *= 40
    model.set_attn_implementation("eager_sparsity")
    item = {"unique_id": "tiny/0", "answer": "1", "question": "What is 1 + 0?"}
    plen = tok(tok.apply_chat_template([{"role": "user", "content": item["question"] + "\nPlease reason step by step."}], tokenize=False, add_generation_prompt=True), return_tensors="pt").input_ids.shape[1]
    small = dict(tau=32, retain=(23, 16, 11, 8), budget=plen + 150)

    def run(name, attn=None):
        p = real(name, n, small["budget"], small["retain"], tau=32, attn=attn)
        r = run_e4.baseline(item, tok, model, device, n, 0, press=p, press_name=name)
        r.update(setting=name, **rc.log_summary(p))
        r.update(real4=True, **p.stats())
        return json.loads(json.dumps(r)), p

    if device == "cpu":
        for name in (VOTE8, TWO):
            fake = replace(_make(name, 0), **small)
            a = run_e4.baseline(item, tok, model, device, n, 0, press=fake, press_name=name)
            a.update(rc.log_summary(fake))
            b, p = run(name, attn="torch")
            same = next((i for i, (x, y) in enumerate(zip(a["output"], b["output"])) if x != y), min(len(a["output"]), len(b["output"])))
            assert a["output"] == b["output"], f"{name}: 생성 글이 {same}/{len(a['output'])}자에서 갈린다"
            assert a["labels"] == b["labels"] and a["labels_each"] == b["labels_each"] and fake.last_log["cache_len"] == p.last_log["cache_len"]
            print(f"check ok: {name} 진짜 저장(풀어서 계산)이 기존 press 와 같은 글·유형·캐시 길이를 낸다 ({n}토큰, 유형 {a['labels']}, 끝 캐시 {b['cache_len']})")
    import contextlib, io                      # 무압축: 진행 줄이 찍히고 글은 그대로다
    a = run_e4.baseline(item, tok, model, device, 600, 0, press=None, press_name="fullkv")
    AttentionInterface.register("eager_sparsity", attn_progress)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        b = run_e4.baseline(item, tok, model, device, 600, 0, press=None, press_name="fullkv")
    AttentionInterface.register("eager_sparsity", rc.attn_combo)
    assert a["output"] == b["output"] and buf.getvalue().startswith("[진행] 512토큰") and f"캐시 {plen + 512}" in buf.getvalue(), buf.getvalue()
    print("check ok: 무압축에 진행 줄을 붙여도 글이 같다 |", buf.getvalue().strip())
    for name in REAL:
        r, p = run(name)
        assert r["gen_len"] == n and r["kv_device"] == "cpu" and r["attn_kernel"] == "freq_attn" and r["select"] == ("chunk4" if name == CHUNK else "kmeans")
        assert max(p.last_log["cache_len"]) <= small["budget"] + 1e-6 and r["kv_bytes_live"] < r["kv_bytes_fullkv_same_len"]
        extra = f"대 {len(r['band_layers'])}개, 끝 캐시 {min(r['cache_len_bands'].values())} ~ {max(r['cache_len_bands'].values())}" if name == CUM else \
            f"조각 고르기 {r['chunk']['picks']}번" if name == CHUNK else f"K-평균 {r['kmeans']['calls']}번"
        print(f"check ok: 작은 무작위 모델(모델 {device}, KV cpu) {name} {n}토큰, 끝 캐시 {r['cache_len']}, 유형 {''.join(sorted(set(r['labels'])))}, "
              f"실제 KV 가 무압축의 {r['kv_bytes_live'] / r['kv_bytes_fullkv_same_len']:.0%}, 토큰당 {r['tpot_ms']['mean']:.0f}ms | {extra}")


if __name__ == "__main__":
    if "--real4" in sys.argv and not torch.cuda.is_available():
        # Mac: 모델(가중치 곱)은 GPU(mps), KV 저장·어텐션은 CPU (run_calib.py 의 같은 줄과 같다)
        run_e4.get_device = lambda: os.environ.get("KV_MODEL_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")
    if "--no-decode-mask" in sys.argv:
        sys.argv.remove("--no-decode-mask")
        mask_off()
    if "fullkv" in sys.argv:                   # 무압축도 512토큰마다 진행 줄을 남긴다
        AttentionInterface.register("eager_sparsity", attn_progress)
    if "--check-e2e" in sys.argv:
        check_e2e(device=next((sys.argv[i + 1] for i, x in enumerate(sys.argv[:-1]) if x == "--device"), "cpu"))
    elif "--check" in sys.argv:
        check_table()
        check_plan()
        check_engine()
    else:
        run_e4.main()
