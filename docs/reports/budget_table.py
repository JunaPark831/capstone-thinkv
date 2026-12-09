"""퇴출 예산별 비교표: 방법 × 예산 → 정답, 생성 길이(무압축 대비), 상한에서 잘림, KV 메모리.

사용: .venv-kvpress/bin/python docs/reports/budget_table.py
읽는 것: thinkv/result/result_s[012]/ (무압축과 예산 1024), thinkv/result/result_budget/b*_s*/ (새 예산, budget 필드)
KV 메모리(MiB) = (문제 글 토큰 × 16 + (끝 캐시 토큰 − 문제 글 토큰) × 평균 비트) / 128. 스케일 저장 비용은 뺀 값. 생성이 끝난 시점 기준이다.
주의: 예산 1024 결과는 유형 판정이 128스텝 평균, result_budget 은 한 스텝 값이다(2026-12-03 변경).
"""
import glob
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

IDS = [64, 66, 68, 72, 75, 76]  # 무압축이 맞히고 ThinKV(예산 1024)가 틀린 문제
NAME = dict(thinkv="ThinKV", tbe_only="퇴출만", periodic="주기 라벨", snapkv="SnapKV", random="무작위 라벨")
CAP = 32768

HALF = (64, 32, 16, 8, 4)  # 논문의 보존 단계. 다른 단계로 돌린 실행은 결과 행의 retain 필드로 구분한다
runs = defaultdict(dict)  # (설정, 예산, 보존 단계) -> {문제 번호: 결과 행}
for f in glob.glob("thinkv/result/result_s[012]/*.jsonl") + glob.glob("thinkv/result/result_budget/*/*.jsonl"):
    for line in open(f):
        r = json.loads(line)
        i = int(r["id"].split("/")[-1])
        if r.get("seed", 0) == 0 and i in IDS:
            runs[Path(f).stem, r.get("budget") or 1024, tuple(r.get("retain") or HALF)][i] = r
full = runs.pop(("fullkv", 1024, HALF))
assert sorted(full) == IDS, "무압축 결과가 6문제 다 있어야 한다"


def mib(r):
    inp = r["input_len"]
    return (inp * 16 + (r["cache_len"] - inp) * (r.get("avg_bits") or 16)) / 128


print("| 방법 | 예산 | 보존 단계 | 정답 | 생성 길이(무압축 대비) | 상한에서 잘림 | 평균 캐시(토큰) | KV 메모리 평균 | 무압축 대비 |")
print("|---|---|---|---|---|---|---|---|---|")
print(f"| 무압축 | 없음 | | {sum(r['correct'] for r in full.values())}/6 | 1.00배 | 0 | 기록 없음 | {st.mean(map(mib, full.values())):.0f}MiB | 100% |")
keys = sorted(runs, key=lambda k: (list(NAME).index(k[0]), k[1], -len(k[2]), k[2]))
step = lambda rt: f"{rt[0]}…{rt[-1]}"
for s, b, rt in keys:
    d = runs[s, b, rt]
    ratio = sum(r["gen_len"] for r in d.values()) / sum(full[i]["gen_len"] for i in d)
    mem = st.mean(mib(r) for r in d.values())
    memr = st.mean(mib(r) / mib(full[i]) for i, r in d.items())
    mc = [r["mean_cache_len"] for r in d.values() if r.get("mean_cache_len")]   # 생성 중 평균. SnapKV 는 기록이 없다
    print(f"| {NAME[s]} | {b} | {step(rt)} | {sum(r['correct'] for r in d.values())}/{len(d)} | {ratio:.2f}배 | "
          f"{sum(r['gen_len'] >= CAP for r in d.values())} | {f'{st.mean(mc):,.0f}' if mc else '기록 없음'} | {mem:.0f}MiB | {100 * memr:.0f}% |")

print("\n문제별: 정답(O/X), 생성 길이, 끝 캐시. 빈칸은 결과 없음.\n")
print("| 방법 | 예산 | 보존 단계 | " + " | ".join(f"{i}번" for i in IDS) + " |")
print("|---|---|---|" + "---|" * len(IDS))
print("| 무압축 | 없음 | | " + " | ".join(f"O {full[i]['gen_len']:,} / {full[i]['cache_len']:,}" for i in IDS) + " |")
for s, b, rt in keys:
    d = runs[s, b, rt]
    print(f"| {NAME[s]} | {b} | {step(rt)} | " + " | ".join(
        f"{'O' if d[i]['correct'] else 'X'} {d[i]['gen_len']:,} / {d[i]['cache_len']:,}" if i in d else "" for i in IDS) + " |")
