"""퇴출 계획 검사. 모델을 올리지 않는다.  .venv-kvpress/bin/python -m pytest tests/test_thinkv_press.py -q

budget=None(퇴출 끔)인데도 전환 구간이 닫힐 때 앞 구간이 줄던 버그(2026-11 실행 30건 오염)를 막는다.
"""
import torch

import thinkv.press as tp
from ondevice.ventuno_cache import Plan
from thinkv.press import ThinKVPress

PROMPT, STEPS = 100, 4096          # 주기 라벨 RRRRRRREET 로 32구간: 전환 구간이 3번 닫힌다


def press_step(budget, **kw):
    p = ThinKVPress(quant="tbq", labels="periodic", budget=budget, **kw)
    p.prompt_len = PROMPT
    return p, p.plan_step


def ondevice_step(budget):
    p = Plan(labels="periodic", budget=budget)
    return p, p.step


def test_no_eviction_when_budget_is_none():
    for make in (press_step, ondevice_step):
        p, step = make(None)
        acts = [a for t in range(1, STEPS + 1) for a in step(t, PROMPT + t)]
        assert not [a for a in acts if a[0] == "evict"], make.__name__
        assert p.log["cache_len"][-1] == PROMPT + STEPS, make.__name__
        assert "T" in p.log["labels"], make.__name__         # 전환 구간이 실제로 닫혔는데도 안 줄었다


def test_budget_still_evicts():
    for budget in (1024, 2000, 3000):
        p, step = press_step(budget)
        n, evicts = PROMPT, 0
        for t in range(1, STEPS + 1):
            n += 1
            for a in step(t, n):
                if a[0] == "evict":                          # ("evict", 시작, 옛 길이, 새 길이)
                    evicts += 1
                    n -= a[2] - a[3]
        assert evicts > 0 and n <= budget and max(p.log["cache_len"]) <= budget, budget


def test_retain_schedule_is_followed():                      # 보존 단계를 바꾸면 구간 길이가 그 값들만 나온다
    retain = (91, 64, 45, 32, 23, 16, 11, 8)                 # 1/√2씩, 바닥 8 (사용자 결정 2026-12-03)
    p, step = press_step(1024, retain=retain)
    for t in range(1, STEPS + 1):
        step(t, PROMPT + sum(s["len"] for s in p.segments) + 1)
    lens = {s["len"] for s in p.segments if s["closed"]}
    assert lens <= {128, *retain} and 8 in lens and 4 not in lens, lens


def test_label_uses_step_at_refresh():                       # 128스텝 평균이면 E, 갱신 시점 한 스텝 값이면 T
    phi = [torch.tensor(0.1)] * 127 + [torch.tensor(0.9)]
    p, q = ThinKVPress(budget=None), Plan(budget=None)
    tp.PHI[:] = phi
    q.phi = list(phi)
    assert p._label(2) == q._label(2) == "T"
    tp.PHI.clear()
