"""실행 결과 요약: finance/gpu/result/*.jsonl → 조합 × 난이도 표와 문제별 표.

  python finance/gpu/summarize.py              # finance/gpu/result
  python finance/gpu/summarize.py 다른폴더

읽는 법
  판정      판정(반려, 경영위원회 회부, 조건부 승인, 승인)이 정답과 같은 건수
  숫자      정답이 0이 아닌 숫자 항목 가운데 맞은 수/전체. 정답이 0인 항목(현금 지급이 없는 건의 합병교부금)은 뺀다.
            문제지의 빈 양식이 0.0이라, 계산하지 않고 양식을 그대로 내도 맞은 것으로 채점되기 때문이다
  빈 양식    숫자 10개를 전부 0으로 낸 건수
  답 냄     생각을 닫고 JSON까지 낸 건수.  잘림 = 생성 상한에 걸린 건수
  남은 사고  끝났을 때 캐시에 남은 생성 토큰 ÷ 생성한 토큰. 압축 없음은 1.00, 퇴출이 일어나면 작아진다
  비트      생성 토큰의 저장 비트 평균(라벨 기준). 16비트로 남는 프롬프트는 빠져 있다 — 전체 KV 절감률이 아니다
"""
import json
import sys
from pathlib import Path

ORDER = ["8b_fullkv", "8b_periodic", "8b_thinkv", "small_fullkv", "small_periodic", "small_thinkv"]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "result"
rows = [json.loads(line) for f in sorted(out.glob("*.jsonl")) for line in f.open(encoding="utf-8") if line.strip()]
assert rows, f"{out}에 결과가 없다"
settings = sorted({r["setting"] for r in rows}, key=lambda s: ORDER.index(s) if s in ORDER else 99)


def mean(xs):
    return sum(xs) / len(xs)


NUM = [k for k in rows[0]["answer"] if k not in ("판정", "근거")]


def real(r):
    """정답이 0이 아닌 숫자 항목: (맞은 수, 전체)."""
    return sum(bool(r["ok"].get(k)) for k in NUM if r["answer"][k] != 0), sum(r["answer"][k] != 0 for k in NUM)


def blank(r):
    return bool(r["got"]) and all(r["got"].get(k) in (0, "0", "0.0") for k in NUM)


print(f"{out} — 결과 {len(rows)}줄, 모델 {sorted({r['model'] for r in rows})}, 임베딩 {sorted({r.get('emb', '?') for r in rows})}\n")
print(f"{'조합':15s}{'난이도':5s}{'건':>3s}{'판정':>5s}{'숫자':>8s}{'빈 양식':>5s}{'답 냄':>5s}{'잘림':>4s}{'생성토큰':>7s}{'토큰/초':>6s}{'남은 사고':>7s}{'비트':>6s}  유형 분포")
for s in settings:
    for level in ("쉬움", "보통", "어려움", "전체"):
        g = [r for r in rows if r["setting"] == s and level in (r["level"], "전체")]
        if not g:
            continue
        labels = "".join(r.get("labels") or "" for r in g)
        dist = " ".join(f"{k}{labels.count(k) * 100 // len(labels)}%" for k in "RET") if labels else "-"
        print(f"{s:15s}{level:5s}{len(g):3d}{sum(bool(r['ok'].get('판정')) for r in g):5d}"
              f"{f'{sum(real(r)[0] for r in g)}/{sum(real(r)[1] for r in g)}':>9s}{sum(blank(r) for r in g):7d}"
              f"{sum(r['parsed'] for r in g):6d}{sum(r['truncated'] for r in g):5d}{mean([r['gen_len'] for r in g]):9.0f}"
              f"{mean([r['tok_per_s'] for r in g]):8.1f}{mean([(r['cache_len'] - r['input_len']) / max(r['gen_len'], 1) for r in g]):9.2f}"
              f"{mean([r['avg_bits'] for r in g]):8.1f}  {dist}")
    print()

print("문제별 (정답이 0이 아닌 숫자 항목 중 맞은 수, 판정이 맞으면 O 틀리면 X, 답을 못 냈으면 -, 상한에서 잘렸으면 !)")
ids = sorted({r["id"] for r in rows}, key=lambda i: (["쉬움", "보통", "어려움"].index(next(r["level"] for r in rows if r["id"] == i)), i))
print(f"{'문제':9s}{'정답 판정':10s}" + "".join(f"{s:>16s}" for s in settings))
for i in ids:
    cells = []
    for s in settings:
        g = [r for r in rows if r["id"] == i and r["setting"] == s]
        cells.append(" ".join(f"{real(r)[0]:2d}{'O' if r['ok'].get('판정') else 'X' if r['parsed'] else '-'}{'!' if r['truncated'] else ''}" for r in g) or "·")
    print(f"{i:9s}{next(r['answer']['판정'] for r in rows if r['id'] == i):10s}" + "".join(f"{c:>16s}" for c in cells))
