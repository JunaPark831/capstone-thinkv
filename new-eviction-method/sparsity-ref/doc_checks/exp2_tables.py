"""실험 2(여러 층 설정 3개 × 10문제 + thinkv_24 4문제) 결과 표를 마크다운으로 낸다 (모델 없음).
사용: .venv-kvpress/bin/python new-eviction-method/sparsity-ref/doc_checks/exp2_tables.py"""
import contextlib, glob, importlib.util, io, json, os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "..", "run")
FULL = os.path.join(HERE, "..", "..", "..", "thinkv", "result")
spec = importlib.util.spec_from_file_location("rd", os.path.join(HERE, "replay_doc.py"))
rd = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(rd)                     # replay(): 라벨만으로 퇴출 계획을 다시 재생

last, nline = {}, Counter()
for f in sorted(glob.glob(RUN + "/*.jsonl")):
    s = os.path.basename(f)[:-6]
    if s.startswith("._"):
        continue
    for l in open(f):
        if l.strip():
            r = json.loads(l); last[(s, r["id"])] = r; nline[s] += 1
full = {}
for f in glob.glob(FULL + "/result_s*/fullkv.jsonl"):
    for l in open(f):
        if l.strip():
            r = json.loads(l)
            if r["seed"] == 0:
                full[r["id"]] = r

NEW = ["thinkv_max_30_top5_7", "thinkv_vote8", "thinkv_spread8u"]
FOUR = ["thinkv_24"] + NEW
SEVEN = ["thinkv_24", "thinkv_new_7"] + NEW + ["periodic", "random"]
P10 = [61, 64, 66, 68, 69, 71, 72, 73, 75, 76]
P8 = [p for p in P10 if p not in (61, 73)]
P6 = [64, 66, 68, 72, 75, 76]
key = lambda p: f"aime2024/{p}"
mark = lambda r: "✓" if r["correct"] else "✗"
ret = lambda L: "%.1f / %.1f / %.1f" % tuple(100 * L.count(x) / len(L) for x in "RET")

print("줄 수:", dict(nline))
print("\n### 한눈에 (10문제). 칸 = 정답, 생성 길이 / 끝 캐시\n")
print("| 문제 | 무압축 | " + " | ".join(f"`{s}`" for s in FOUR) + " |\n|" + "---|" * (len(FOUR) + 2))
for p in P10:
    f = full[key(p)]
    print(f"| {p} | {mark(f)} {f['gen_len']} / {f['cache_len']} | " + " | ".join(
        f"{mark(last[(s, key(p))])} {last[(s, key(p))]['gen_len']} / {last[(s, key(p))]['cache_len']}" for s in FOUR) + " |")
for nm, ps in (("정답 수 (10문제)", P10), ("정답 수 (61·73번을 뺀 8문제)", P8), ("정답 수 (실험 1 의 6문제)", P6)):
    print(f"| {nm} | {sum(full[key(p)]['correct'] for p in ps)}/{len(ps)} | " + " | ".join(
        f"{sum(last[(s, key(p))]['correct'] for p in ps)}/{len(ps)}" for s in FOUR) + " |")

print("\n### 일곱 설정, 실험 1 의 6문제. 칸 = 정답, 생성 길이\n")
print("| 문제 | 무압축 | " + " | ".join(f"`{s}`" for s in SEVEN) + " |\n|" + "---|" * (len(SEVEN) + 2))
for p in P6:
    print(f"| {p} | {mark(full[key(p)])} {full[key(p)]['gen_len']} | " + " | ".join(
        f"{mark(last[(s, key(p))])} {last[(s, key(p))]['gen_len']}" for s in SEVEN) + " |")
print("| 정답 수 | 6/6 | " + " | ".join(f"{sum(last[(s, key(p))]['correct'] for p in P6)}/6" for s in SEVEN) + " |")

def summary(title, settings, ps):
    print(f"\n### 요약: {title}\n")
    print("| 설정 | 정답 | 평균 캐시 | 끝 캐시 평균 | 생성 길이 평균 | 상한에서 잘림 | 무압축 평균 캐시 대비 | R/E/T 합산 (%) | T 구간 / 전체 구간 |\n|" + "---|" * 9)
    fm = sum(full[key(p)]["input_len"] + full[key(p)]["gen_len"] / 2 for p in ps) / len(ps)
    print(f"| 무압축 | {sum(full[key(p)]['correct'] for p in ps)}/{len(ps)} | 약 {fm:.1f} | {sum(full[key(p)]['cache_len'] for p in ps) / len(ps):.1f} | "
          f"{sum(full[key(p)]['gen_len'] for p in ps) / len(ps):.1f} | {sum(full[key(p)]['truncated'] for p in ps)} | 1 | – | – |")
    for s in settings:
        R = [last[(s, key(p))] for p in ps]
        L = "".join(r["labels"] for r in R)
        mc = sum(r["mean_cache_len"] for r in R) / len(R)
        okp = "·".join(str(p) for p in ps if last[(s, key(p))]["correct"])
        print(f"| `{s}` | {sum(r['correct'] for r in R)}/{len(R)} ({okp}) | {mc:.1f} | {sum(r['cache_len'] for r in R) / len(R):.1f} | "
              f"{sum(r['gen_len'] for r in R) / len(R):.1f} | {sum(r['truncated'] for r in R)} | 1/{fm / mc:.2f} | {ret(L)} | {L.count('T')} / {len(L)} |")

summary("네 설정, 10문제", FOUR, P10)
summary("네 설정, 무압축이 맞힌 8문제 (61·73번 제외)", FOUR, P8)
summary("일곱 설정, 실험 1 의 6문제", SEVEN, P6)

bad = 0
for s in FOUR:
    ps = P10 if s in NEW else [61, 69, 71, 73]
    print(f"\n### 상세: `{s}`" + ("" if s in NEW else " (새로 돌린 4문제)") + "\n")
    print("| 문제 | 정답 | 생성 길이 | 끝 캐시 | 평균 캐시 | 퇴출 횟수 | R/E/T (%) | 구간 수 R / E / T | 시간 (초) |\n|" + "---|" * 9)
    for p in ps:
        r = last[(s, key(p))]; L = r["labels"]
        print(f"| {p} | {mark(r)} | {r['gen_len']}{' (잘림)' if r['truncated'] else ''} | {r['cache_len']} | {r['mean_cache_len']:.0f} | {r['n_evictions']} | "
              f"{ret(L)} | {L.count('R')} / {L.count('E')} / {L.count('T')} | {r['seconds']:.0f} |")

print("\n### 퇴출 내역 (라벨로 다시 계산)\n")
print("| 설정 | 문제 | 정답 | T 규칙 횟수 | T 규칙이 버린 칸 | 예산 규칙 스텝 | 예산 규칙이 버린 칸 | 바닥 / 닫힌 구간 | 최대 캐시 |\n|" + "---|" * 9)
tot = {}
for s in FOUR:
    for p in P10:
        r = last[(s, key(p))]
        o = rd.replay(r["labels"], r["input_len"], r["gen_len"])
        ok = o["end"] == r["cache_len"] and abs(o["mean"] - r["mean_cache_len"]) < 1e-6 and o["nev"] == r["n_evictions"]
        bad += not ok
        tot.setdefault(s, []).append((p, o))
        if s in NEW or p in (61, 69, 71, 73):
            print(f"| `{s}` | {p} | {mark(r)} | {o['t_events']} | {o['t_drop']} | {o['b_steps']} | {o['b_drop']} | {o['floor']} / {o['closed']} | {o['mx']} |")
print(f"\n재생이 기록과 다른 줄: {bad} (40줄 중)")
for title, ps in (("10문제 합", P10), ("8문제 합 (61·73번 제외)", P8)):
    print(f"\n### 퇴출 내역 {title}\n")
    print("| 설정 | 퇴출 횟수 | T 규칙 횟수 | T 규칙이 버린 칸 | 예산 규칙 스텝 | 예산 규칙이 버린 칸 | 버린 칸 중 예산 규칙 몫 | 바닥 / 닫힌 구간 | 끝에 남은 생성 칸 |\n|" + "---|" * 9)
    for s in FOUR:
        t = {k: sum(o[k] for p, o in tot[s] if p in ps) for k in ("nev", "t_events", "t_drop", "b_steps", "b_drop", "floor", "closed", "kept", "put")}
        print(f"| `{s}` | {t['nev']} | {t['t_events']} | {t['t_drop']} | {t['b_steps']} | {t['b_drop']} | {100 * t['b_drop'] / (t['b_drop'] + t['t_drop']):.1f}% | "
              f"{t['floor']} / {t['closed']} ({100 * t['floor'] / t['closed']:.0f}%) | {100 * t['kept'] / t['put']:.1f}% |")

LAYERS = {"thinkv_max_30_top5_7": ["256 상위5 7", "256 최댓값 30"],
          "thinkv_vote8": ["256 상위5 18", "256 상위5 13", "256 최댓값 30", "256 상위5 14", "256 최댓값 9", "512 상위5 3", "512 상위5 19", "512 최댓값 24"],
          "thinkv_spread8u": ["256 상위5 7", "512 상위5 19", "256 상위5 8", "256 상위5 14", "512 상위5 23", "512 상위5 3", "512 상위5 24", "256 최댓값 21"]}
print("\n### 층마다 낸 라벨 (labels_each, 10문제를 합쳐 셈)\n")
for s in NEW:
    each, voted = [], []
    for p in P10:
        r = last[(s, key(p))]
        assert len(r["labels_each"]) == len(r["labels"]) - 1 and all(len(x) == len(LAYERS[s]) for x in r["labels_each"])
        each += r["labels_each"]; voted += list(r["labels"][1:])
    n = len(each)
    tie = sum(sorted(Counter(x).values())[-1] == (sorted(Counter(x).values())[-2] if len(set(x)) > 1 else -1) for x in each)
    same = sum(len(set(x)) == 1 for x in each)
    print(f"**`{s}`** — 구간 {n}개(첫 구간 제외). 투표 결과 R/E/T {ret(''.join(voted))}. 동률 구간 {100 * tie / n:.1f}%, 모든 층이 같은 라벨 {100 * same / n:.1f}%.\n")
    print("| 글자 순서 | 층 | 이 층의 R/E/T (%) | 투표 결과와 같은 구간 (%) |\n|---|---|---|---|")
    for i, nm in enumerate(LAYERS[s]):
        col = "".join(x[i] for x in each)
        print(f"| {i + 1} | {nm} | {ret(col)} | {100 * sum(a == b for a, b in zip(col, voted)) / n:.1f} |")
    print()

print("### 같은 문제에서 출력이 글자까지 같은 설정 쌍")
for p in P10:
    seen = {}
    for s in SEVEN:
        r = last.get((s, key(p)))
        if r:
            seen.setdefault(r["output"], []).append(s)
    for v in seen.values():
        if len(v) > 1:
            print(f"- {p}번: {', '.join(v)}")
