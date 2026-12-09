"""exp4_real.py 가 남긴 생성 토큰을 앞에서부터 K개만 남겨(= 상한이 K였다면) pilot.grade()가 무엇을 기록했을지 본다.
같은 시드의 샘플링은 상한이 달라도 앞 K토큰이 같으므로, 한 번의 긴 생성으로 모든 상한을 볼 수 있다.

  HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 .venv-kvpress/bin/python exp4_prefix.py <토크나이저 경로> <결과 json 또는 partial.json> <문제 id>
"""
import json
import re
import sys

from transformers import AutoTokenizer

ROOT = "~/dev/thinkv-kvpress"
sys.path[:0] = [ROOT + "/finance/gpu"]
import pilot

tok = AutoTokenizer.from_pretrained(sys.argv[1])
d = json.loads(open(sys.argv[2], encoding="utf-8").read())
ans = pilot.solve({c["id"]: c for c in pilot.load_cases()}[sys.argv[3]])
ids = d["new_ids"]
full = tok.decode(ids, skip_special_tokens=True)
n = len(ids)
print(f"생성 {n}토큰, 글자 {len(full)}, '</think>' 있음: {'</think>' in full}")
RX = re.compile(r"\{[^{}]*\"판정\"[^{}]*\}")
ms = list(RX.finditer(full))
close = full.rfind("</think>")
print(f"정규식 일치 {len(ms)}개. 마지막 </think>의 글자 위치: {close}")
for m in ms:
    where = "생각 안" if (close < 0 or m.start() < close) else "생각 밖(최종 답)"
    try:
        json.loads(m.group())
        js = "json.loads 됨"
    except json.JSONDecodeError as e:
        js = f"json.loads 실패({e.msg})"
    print(f"   글자 {m.start()}~{m.end()} [{where}] {js}: {m.group()[:160]!r}")

# 상한 K마다 pilot이 적었을 값
state, runs = None, []
step = 1 if n <= 9000 else 4
for k in list(range(step, n, step)) + [n]:
    text = tok.decode(ids[:k], skip_special_tokens=True)
    ok, got = pilot.grade(text, ans)
    cur = (got is not None, sum(ok.values()), "</think>" in text)
    if cur != state:
        runs.append([k, k, cur])
        state = cur
    else:
        runs[-1][1] = k
print("상한 K(토큰)에 따른 기록 (K 구간: parsed, 맞은항목, 그 시점에 </think>가 있었나)")
bad = 0
for a, b, (parsed, n_ok, closed) in runs:
    flag = "  <-- 생각 안의 글이 채점됨" if parsed and not closed else ""
    bad += (b - a + step) if parsed and not closed else 0
    print(f"   K={a:5d}~{b:5d}: parsed={parsed!s:5s} n_ok={n_ok:2d}/11 think_closed={closed!s:5s}{flag}")
print(f"생각이 닫히지 않았는데 parsed=True 로 적히는 상한 K의 수: 약 {bad} / {n}")
