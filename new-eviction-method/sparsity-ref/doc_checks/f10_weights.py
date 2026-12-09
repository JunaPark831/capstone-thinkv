"""지적 10 확인: 표에 무게(3봉 문제 수)를 줬을 때 동률 구간 수와 T 증가. torch 없이 run_calib.py 의 문턱·동률 규칙을 그대로 옮김."""
import sys
import numpy as np
import os as _os
H = sys.argv[1] if len(sys.argv) > 1 else _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")
probs = ['0000', '0001', '0002', '0003', '0004', '0005', '0006', '0009', '0012']
Z = {p: {256: np.load(f'{H}/phi/{p}.npz'), 512: np.load(f'{H}/phi_win512/{p}.npz')} for p in probs}
key = {'max': 'max1', 'top5': 'top5'}
COMBOS = {
    "thinkv_max_30_top5_7": (7, "top5", (0.339, 0.443), [(30, "max", (0.2549, 0.4685), 256)]),
    "thinkv_vote8": (18, "top5", (0.2983, 0.4323), [
        (13, "top5", (0.3563, 0.4874), 256), (30, "max", (0.2549, 0.4685), 256), (14, "top5", (0.3767, 0.4936), 256),
        (9, "max", (0.2981, 0.4577), 256), (3, "top5", (0.3394, 0.4790), 512), (19, "top5", (0.3631, 0.5506), 512),
        (24, "max", (0.4883, 0.6740), 512)]),
    "thinkv_spread8u": (7, "top5", (0.3477, 0.4492), [
        (19, "top5", (0.3631, 0.5506), 512), (8, "top5", (0.2880, 0.4012), 256), (14, "top5", (0.3767, 0.4936), 256),
        (23, "top5", (0.3210, 0.4805), 512), (3, "top5", (0.3394, 0.4790), 512), (24, "top5", (0.3323, 0.4552), 512),
        (21, "max", (0.2430, 0.4330), 256)]),
    "thinkv_max30_top5_13_18": (18, "top5", (0.2983, 0.4323), [(30, "max", (0.2549, 0.4685), 256), (13, "top5", (0.3563, 0.4874), 256)]),
}
W = {(256, 'top5', 18): 9, (256, 'top5', 13): 8, (256, 'max', 30): 8, (256, 'top5', 14): 7, (256, 'max', 9): 7, (512, 'top5', 3): 7,
     (512, 'top5', 19): 7, (512, 'max', 24): 7, (256, 'top5', 7): 6, (256, 'top5', 8): 6, (512, 'top5', 23): 6, (512, 'top5', 24): 6, (256, 'max', 21): 6}


def classify(phi, th):
    return "R" if phi != phi else "E" if phi < th[0] else "R" if phi < th[1] else "T"


def decide(labs, ws):
    n = {x: sum(w for l, w in zip(labs, ws) if l == x) for x in "RET"}
    top = [x for x in "RET" if n[x] == max(n.values())]
    lab = top[0] if len(top) == 1 else "E" if top == ["E", "T"] else "R"
    return lab, len(top) > 1


for name, (L0, r0, t0, ex) in COMBOS.items():
    V = [(L0, r0, t0, 256)] + ex
    ws = [W[(w, r, L)] for L, r, t, w in V]
    A = np.concatenate([np.array([[classify(float(a), t) for a in Z[p][w][key[r]][L][127::128]] for L, r, t, w in V]) for p in probs], axis=1)
    n = A.shape[1]
    o1 = [decide(list(c), [1] * len(ws)) for c in A.T]
    o2 = [decide(list(c), ws) for c in A.T]
    l1 = np.array([a for a, _ in o1]); l2 = np.array([a for a, _ in o2])
    t1 = sum(b for _, b in o1); t2 = sum(b for _, b in o2)
    c1 = [int(np.sum(l1 == x)) for x in "RET"]; c2 = [int(np.sum(l2 == x)) for x in "RET"]
    print(f"{name}: 구간 {n}, 무게 {ws}")
    print(f"   1층 1표 R/E/T {c1} = {'/'.join('%.1f' % (100 * x / n) for x in c1)} | 동률 {t1} ({100 * t1 / n:.1f}%)")
    print(f"   무게    R/E/T {c2} = {'/'.join('%.1f' % (100 * x / n) for x in c2)} | 동률 {t2} ({100 * t2 / n:.1f}%)")
    print(f"   T {c1[2]} → {c2[2]} ({100 * (c2[2] - c1[2]) / n:+.2f}%p), 라벨 바뀐 구간 {int(np.sum(l1 != l2))} ({100 * np.mean(l1 != l2):.1f}%)")
