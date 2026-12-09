"""s1K 9문제에서 설정별 라벨 비율을 다시 센다 (모델 없음, phi/ 와 phi_win512/ 만 읽는다)."""
import glob, os
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SINGLE = {"thinkv_24": (256, "max1", 24, (0.2955, 0.4932)), "thinkv_new_7": (256, "top5", 7, (0.339, 0.443))}
COMBO = {
    "thinkv_max_30_top5_7": [(256, "top5", 7, (0.339, 0.443)), (256, "max1", 30, (0.2549, 0.4685))],
    "thinkv_vote8": [(256, "top5", 18, (0.2983, 0.4323)), (256, "top5", 13, (0.3563, 0.4874)), (256, "max1", 30, (0.2549, 0.4685)),
                     (256, "top5", 14, (0.3767, 0.4936)), (256, "max1", 9, (0.2981, 0.4577)), (512, "top5", 3, (0.3394, 0.4790)),
                     (512, "top5", 19, (0.3631, 0.5506)), (512, "max1", 24, (0.4883, 0.6740))],
    "thinkv_spread8u": [(256, "top5", 7, (0.3477, 0.4492)), (512, "top5", 19, (0.3631, 0.5506)), (256, "top5", 8, (0.2880, 0.4012)),
                        (256, "top5", 14, (0.3767, 0.4936)), (512, "top5", 23, (0.3210, 0.4805)), (512, "top5", 3, (0.3394, 0.4790)),
                        (512, "top5", 24, (0.3323, 0.4552)), (256, "max1", 21, (0.2430, 0.4330))],
}
probs = sorted(os.path.basename(f)[:-4] for f in glob.glob(D + "/phi/*.npz"))
Z = {(w, p): np.load(f"{D}/{'phi' if w == 256 else 'phi_win512'}/{p}.npz") for w in (256, 512) for p in probs}

def lab(w, ref, L, th, p):
    v = Z[w, p][ref][L][127::128]
    return np.where(np.isnan(v), "R", np.where(v < th[0], "E", np.where(v < th[1], "R", "T")))

def combine(cols):
    out, tie, same = [], 0, 0
    kinds = {"ET": 0, "RE": 0, "RT": 0, "RET": 0}
    for row in zip(*cols):
        n = {x: row.count(x) for x in "RET"}
        top = [x for x in "RET" if n[x] == max(n.values())]
        if len(top) == 1:
            out.append(top[0])
        else:
            tie += 1
            kinds["".join(sorted(top, key="RET".index))] += 1
            out.append("E" if top == ["E", "T"] else "R")
        same += len(set(row)) == 1
    return np.array(out), tie, same, kinds

def pct(a):
    return "/".join(f"{100 * np.mean(a == x):.1f}" for x in "RET")

allres = {}
for name, cfg in SINGLE.items():
    allres[name] = {p: (lab(*cfg, p), 0, 0, {}) for p in probs}
for name, layers in COMBO.items():
    allres[name] = {p: combine([lab(*c, p) for c in layers]) for p in probs}
print("문제별 구간 수:", {p: len(allres["thinkv_24"][p][0]) for p in probs})
for name, r in allres.items():
    a = np.concatenate([r[p][0] for p in probs])
    tie = sum(r[p][1] for p in probs); same = sum(r[p][2] for p in probs)
    kinds = {k: sum(r[p][3].get(k, 0) for p in probs) for k in ("ET", "RE", "RT", "RET")}
    per = np.array([[100 * np.mean(r[p][0] == x) for x in "RET"] for p in probs])
    print(f"{name:22s} 합산 {pct(a)} | 구간 {'/'.join(str(int(np.sum(a == x))) for x in 'RET')} (총 {len(a)}) | 동률 {100 * tie / len(a):.1f}% {kinds} | 모든 층 일치 {100 * same / len(a):.1f}% | 문제별 단순 평균 {'/'.join(f'{x:.1f}' for x in per.mean(0))}")
print()
print("문제 | 구간 | " + " | ".join(allres))
for p in probs:
    print(p, len(allres["thinkv_24"][p][0]), " | ".join(pct(allres[n][p][0]) for n in allres))
print()
seen = set()
for name, layers in COMBO.items():
    for c in layers:
        if c in seen: continue
        seen.add(c)
        a = np.concatenate([lab(*c, p) for p in probs])
        print(f"단독 {c[0]} {c[1]} {c[2]:2d} {c[3][0]:.4f}/{c[3][1]:.4f}: {pct(a)}")

# ---- 02:15~02:22 에 검토한 9개 층 안 (그때 동률 규칙: 동률은 모두 R) ----
V9 = COMBO["thinkv_vote8"] + [(512, "max1", 23, (0.4247, 0.6084))]
def votes(layers, p, mean=False):
    cols = []
    for w, ref, L, th in layers:
        v = Z[w, p][ref][L]
        if mean:
            n = len(v[127::128])
            x = np.array([np.nanmean(v[i * 128:(i + 1) * 128]) for i in range(n)])
        else:
            x = v[127::128]
        cols.append(np.where(x < th[0], "E", np.where(x < th[1], "R", "T")))
    return np.array(cols)          # 층 × 구간
def plurality_old(c):
    out = []
    for row in c.T:
        n = {x: int(np.sum(row == x)) for x in "RET"}
        top = [x for x in "RET" if n[x] == max(n.values())]
        out.append(top[0] if len(top) == 1 else "R")
    return np.array(out)
def majority(c, kT=5):
    out = []
    for row in c.T:
        n = {x: int(np.sum(row == x)) for x in "RET"}
        out.append("T" if n["T"] >= kT else "E" if n["E"] >= 5 else "R" if True else "")
    return np.array(out)
C = {p: votes(V9, p) for p in probs}
cat = lambda f: np.concatenate([f(C[p]) for p in probs])
a = cat(plurality_old); print("vote9 최다 득표(동률 R):", pct(a))
undec = np.concatenate([[max(int(np.sum(row == x)) for x in "RET") < 5 for row in C[p].T] for p in probs])
print("vote9 과반(5표) 규칙:", pct(cat(lambda c: majority(c, 5))), "| 과반 없는 구간 %.1f%%" % (100 * undec.mean()))
print("vote9 T 는 6표 이상:", pct(cat(lambda c: majority(c, 6))))
print("vote9 T 는 7표 이상:", pct(cat(lambda c: majority(c, 7))))
def first_T(c):
    l = plurality_old(c).copy()
    for i in range(len(l) - 1, 0, -1):
        if l[i] == "T" and l[i - 1] == "T":
            l[i] = "R"
    return l
print("vote9 연속 T 는 첫 구간만:", pct(cat(first_T)))
Cm = {p: votes(V9, p, mean=True) for p in probs}
print("vote9 128스텝 평균 판정:", pct(np.concatenate([plurality_old(Cm[p]) for p in probs])))
# 두 층: 논문식 평균, 하나라도 T
th = ((0.2549 + 0.339) / 2, (0.4685 + 0.443) / 2)
x = np.concatenate([((Z[256, p]["max1"][30] + Z[256, p]["top5"][7]) / 2)[127::128] for p in probs])
print("두 층 희소도 평균(문턱 %.3f/%.3f): R/E/T %.0f/%.0f/%.0f" % (*th, 100 * np.mean((x >= th[0]) & (x < th[1])), 100 * np.mean(x < th[0]), 100 * np.mean(x >= th[1])))
A = np.concatenate([lab(256, "max1", 30, (0.2549, 0.4685), p) for p in probs]); B = np.concatenate([lab(256, "top5", 7, (0.339, 0.443), p) for p in probs])
either = np.where((A == "T") | (B == "T"), "T", np.where(A == B, A, "R"))
print("두 층 하나라도 T 면 T:", pct(either), "| 두 판정 일치율 %.1f%%" % (100 * np.mean(A == B)))
# vote9 지금 규칙, 한 층씩 뺀 것은 verify_extra_out 에 있음
