"""라벨만으로 퇴출 계획을 다시 재생한다 (모델 없음). press.py 의 plan_step 과 같은 순서."""
import json, glob, os
RUN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "run")
RETAIN = (91, 64, 45, 32, 23, 16, 11, 8)
TAU = 128

def replay(labels, prompt_len, gen_len, budget=3000, retain=RETAIN):
    segs, cl = [], []
    t_events = t_drop = b_steps = b_drop = 0
    def bump(s):
        if s["level"] >= len(retain):
            return 0
        s["level"] += 1
        new = min(s["len"], retain[s["level"] - 1])
        d = s["len"] - new
        s["len"] = new
        return d
    for t in range(1, gen_len):
        m = (t - 1) // TAU + 1
        if (t - 1) % TAU == 0:
            if m > 1:
                prev = segs[-1]
                prev["closed"] = True
                if prev["type"] == "T":
                    t_events += 1
                    for s in segs[:-1]:
                        t_drop += bump(s)
            segs.append({"type": labels[m - 1], "level": 0, "len": 0, "closed": False})
        segs[-1]["len"] += 1
        total = prompt_len + sum(s["len"] for s in segs)
        hit = False
        while total > budget:
            cand = [i for i, s in enumerate(segs) if s["closed"] and s["level"] < len(retain)]
            if not cand:
                break
            typ = next(x for x in "TER" if any(segs[i]["type"] == x for i in cand))
            i = min(i for i in cand if segs[i]["type"] == typ)
            d = bump(segs[i])
            total -= d
            b_drop += d
            hit = True
        b_steps += hit
        cl.append(total)
    closed = [s for s in segs if s["closed"]]
    return dict(end=cl[-1], mean=sum(cl) / len(cl), mx=max(cl),
                nev=sum(b < a + 1 for a, b in zip(cl, cl[1:])),
                t_events=t_events, t_drop=t_drop, b_steps=b_steps, b_drop=b_drop,
                floor=sum(s["level"] == len(retain) for s in closed), closed=len(closed),
                kept=sum(s["len"] for s in segs), put=gen_len - 1)

last = {}
for f in sorted(glob.glob(RUN + "/*.jsonl")):
    s = os.path.basename(f)[:-6]
    for l in open(f):
        if l.strip():
            r = json.loads(l)
            last[(s, r["id"])] = r
ORDER = ["thinkv_24", "thinkv_new_7", "periodic", "random"]
IDS = [64, 66, 68, 72, 75, 76]
bad = 0
for s in ORDER:
    tot = dict(nev=0, t_events=0, t_drop=0, b_steps=0, b_drop=0, floor=0, closed=0, kept=0, put=0)
    for n in IDS:
        r = last[(s, f"aime2024/{n}")]
        o = replay(r["labels"], r["input_len"], r["gen_len"])
        ok = (o["end"] == r["cache_len"] and abs(o["mean"] - r["mean_cache_len"]) < 1e-6 and o["nev"] == r["n_evictions"])
        bad += not ok
        print(f"{s:13s} {n} {'O' if r['correct'] else 'X'} 재생일치={ok} 끝={o['end']} 평균={o['mean']:.1f} 최대={o['mx']} 퇴출스텝={o['nev']} "
              f"T규칙={o['t_events']}회/{o['t_drop']}칸 예산규칙={o['b_steps']}스텝/{o['b_drop']}칸 바닥={o['floor']}/{o['closed']} 남김={o['kept']}/{o['put']}")
        for k in tot: tot[k] += o[k]
    share = 100 * tot["b_drop"] / (tot["b_drop"] + tot["t_drop"])
    print(f"  == {s}: 퇴출스텝 {tot['nev']} | T규칙 {tot['t_events']}회 {tot['t_drop']}칸 | 예산규칙 {tot['b_steps']}스텝 {tot['b_drop']}칸 | 예산규칙 몫 {share:.1f}% | "
          f"바닥 {tot['floor']}/{tot['closed']} ({100*tot['floor']/tot['closed']:.0f}%) | 남김/넣음 {100*tot['kept']/tot['put']:.1f}%")
print("재생이 기록과 다른 줄:", bad)

import numpy as np
rows = []
for s in ORDER:
    for n in IDS:
        r = last[(s, f"aime2024/{n}")]
        o = replay(r["labels"], r["input_len"], r["gen_len"])
        L = r["labels"]
        rows.append((int(r["correct"]), 100 * L.count("T") / len(L), L.count("T"), r["gen_len"], o["floor"]))
a = np.array(rows, float)
ok, ng = a[a[:, 0] == 1], a[a[:, 0] == 0]
def line(nm, x):
    print(f"{nm} {len(x)}줄: T비율 평균 {x[:, 1].mean():.1f} ({x[:, 1].min():.1f}~{x[:, 1].max():.1f}), T 구간 수 {x[:, 2].mean():.1f}, 생성 {x[:, 3].mean():.1f}, 바닥 {x[:, 4].mean():.1f}")
print()
line("맞힌", ok)
line("틀린", ng)
for j, nm in enumerate(["T%", "T 구간 수", "생성 길이", "바닥 구간 수"], 1):
    print("정답과의 상관", nm, "%.2f" % np.corrcoef(a[:, 0], a[:, j])[0, 1])
