"""vote8 의 층별 라벨(labels_each)로 층마다 라벨을 따로 다는 방식(thinkv_strong_perlayer8)을 미리 본다 (모델 없음, 같은 생성 길이를 가정). 문서 7.7절."""
import contextlib, importlib.util, io, json, os, sys
from collections import Counter
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
spec = importlib.util.spec_from_file_location("rd", D + "/doc_checks/replay_doc.py")
rd = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(rd)
ORDER = [18, 13, 30, 14, 9, 3, 19, 24]            # labels_each 의 글자 순서 (vote8)
DEPTH = sorted(ORDER)                             # 3 9 13 14 18 19 24 30
BAND = {3: 9, 9: 4, 13: 1, 14: 4, 18: 1, 19: 5, 24: 6, 30: 2}   # 그 층부터 다음 측정 층 전까지의 층 수 (0~2번은 3번을 따름)
assert sum(BAND.values()) == 32
rows = {int(r["id"].split("/")[1]): r for r in map(json.loads, open(D + "/run/thinkv_vote8.jsonl"))}
P10 = [61, 64, 66, 68, 69, 71, 72, 73, 75, 76]; P8 = [p for p in P10 if p not in (61, 73)]
col = lambda r, L: "R" + "".join(s[ORDER.index(L)] for s in r["labels_each"])
# 검산: 투표 라벨을 재생하면 기록과 같아야 한다
for p in P10:
    r = rows[p]; o = rd.replay(r["labels"], r["input_len"], r["gen_len"])
    assert o["end"] == r["cache_len"] and abs(o["mean"] - r["mean_cache_len"]) < 1e-6, p
for name, ps in (("10문제", P10), ("8문제", P8)):
    print(f"\n== {name} ==")
    print("층 | 맡는 층 수 | R/E/T % | 평균 캐시 | 끝 캐시 평균")
    wm = we = 0; tw = 0
    for L in DEPTH:
        lab = "".join(col(rows[p], L)[1:] for p in ps)
        o = [rd.replay(col(rows[p], L), rows[p]["input_len"], rows[p]["gen_len"]) for p in ps]
        m = sum(x["mean"] for x in o) / len(ps); e = sum(x["end"] for x in o) / len(ps)
        wm += BAND[L] * m; we += BAND[L] * e; tw += BAND[L] * lab.count("T") / len(lab)
        print(f"{L:2d} | {BAND[L]} | " + " / ".join(f"{100*lab.count(x)/len(lab):.1f}" for x in "RET") + f" | {m:.1f} | {e:.1f}")
    vm = sum(rows[p]["mean_cache_len"] for p in ps) / len(ps); ve = sum(rows[p]["cache_len"] for p in ps) / len(ps)
    vl = "".join(rows[p]["labels"][1:] for p in ps)
    print(f"층 수로 가중한 평균: 평균 캐시 {wm/32:.1f}, 끝 캐시 {we/32:.1f}, T 비율 {100*tw/32:.1f}%")
    print(f"지금 vote8(투표): 평균 캐시 {vm:.1f}, 끝 캐시 {ve:.1f}, T 비율 {100*vl.count('T')/len(vl):.1f}%")
    # 깊이 방향으로 라벨이 몇 번 바뀌나
    ch = Counter(); nT = Counter(); n = 0
    for p in ps:
        for s in rows[p]["labels_each"]:
            d = [s[ORDER.index(L)] for L in DEPTH]
            ch[sum(a != b for a, b in zip(d, d[1:]))] += 1; nT[d.count("T")] += 1; n += 1
    print("구간 수", n, "| 깊이 방향 라벨 바뀜 횟수 분포(%):", {k: round(100*v/n, 1) for k, v in sorted(ch.items())}, "| 평균", round(sum(k*v for k, v in ch.items())/n, 2))
    print("T 라고 한 층 수 분포(%):", {k: round(100*v/n, 1) for k, v in sorted(nT.items())})
    # 문제별: 층 사이 평균 캐시 차이
    for p in ps:
        ms = {L: rd.replay(col(rows[p], L), rows[p]["input_len"], rows[p]["gen_len"])["mean"] for L in DEPTH}
        w = sum(BAND[L] * ms[L] for L in DEPTH) / 32
        print(f"  {p}: 투표 {rows[p]['mean_cache_len']:.0f} | 층별 최소 {min(ms.values()):.0f}(층 {min(ms, key=ms.get)}) ~ 최대 {max(ms.values()):.0f}(층 {max(ms, key=ms.get)}) | 가중 평균 {w:.0f}")
