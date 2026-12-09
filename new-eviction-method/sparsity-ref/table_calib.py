"""run/*.jsonl → 설정 × 문제 표: 정답, 생성 길이, 평균·끝 캐시, R/E/T 구간 비율, T 횟수, 끝났을 때 바닥(8토큰)까지 줄어든 구간 수.
바닥 구간 수는 결과에 남은 라벨로 퇴출 계획만 다시 계산한 값 (모델 없이, 프롬프트 제외).
  .venv-kvpress/bin/python new-eviction-method/sparsity-ref/table_calib.py"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from thinkv.press import ThinKVPress   # noqa: E402

ORDER = ["thinkv_new_7", "thinkv_24", "periodic", "random"]


def floor_segments(r):
    p = ThinKVPress(budget=r["budget"], retain=tuple(r["retain"]), quant=None, labels="periodic")
    p._label = lambda m: r["labels"][m - 1]
    p.prompt_len = 0
    for t in range(1, r["gen_len"]):
        p.plan_step(t, sum(s["len"] for s in p.segments) + 1)
    return sum(s["closed"] and s["level"] == len(p.retain) for s in p.segments)


rows = {}
for s in ORDER:
    f = HERE / "run" / f"{s}.jsonl"
    for r in map(json.loads, filter(str.strip, f.open())) if f.exists() else []:
        rows.setdefault((s, r["id"]), r)                 # 같은 (설정, 문제)가 두 줄이면 먼저 것
ids = sorted({i for _, i in rows})
print(f"{'문제':5s} {'설정':13s} {'정답':4s} {'생성':>6s} {'평균캐시':>7s} {'끝캐시':>6s}  {'R/E/T %':>12s} {'T수':>4s} {'구간':>4s} {'바닥':>4s}")
for i in ids:
    for s in ORDER:
        r = rows.get((s, i))
        if not r:
            print(f"{i[-2:]:5s} {s:13s} (남음)")
            continue
        L = r["labels"]
        ret = "/".join(f"{100 * L.count(x) / len(L):.0f}" for x in "RET")
        print(f"{i[-2:]:5s} {s:13s} {'O' if r['correct'] else 'X':4s} {r['gen_len']:6d} {r['mean_cache_len']:7.0f} {r['cache_len']:6d}  {ret:>12s} {L.count('T'):4d} {len(L):4d} {floor_segments(r):4d}")
print()
for s in ORDER:
    rs = [rows[(s, i)] for i in ids if (s, i) in rows]
    print(f"{s:13s} 맞힘 {sum(r['correct'] for r in rs)}/{len(rs)}, 평균 캐시 평균 {sum(r['mean_cache_len'] for r in rs) / max(len(rs), 1):.0f}")
