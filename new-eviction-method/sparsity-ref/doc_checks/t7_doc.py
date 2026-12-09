import glob, os
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
probs = sorted(os.path.basename(f)[:-4] for f in glob.glob(D + "/phi/*.npz"))
def lab(x, th):
    return np.where(x < th[0], "E", np.where(x < th[1], "R", "T"))
for name, ref, L, th in (("기존 24번 층(최댓값)", "max1", 24, (0.2955, 0.4932)), ("새 7번 층(상위5)", "top5", 7, (0.339, 0.443))):
    near, n, same, m, flip, k = 0, 0, 0, 0, 0, 0
    for p in probs:
        v = np.load(f"{D}/phi/{p}.npz")[ref][L]
        near += int(np.sum((np.abs(v - th[0]) <= 0.03) | (np.abs(v - th[1]) <= 0.03))); n += len(v)
        one = v[127::128]
        mean = np.array([v[i * 128:(i + 1) * 128].mean() for i in range(len(one))])
        a, b = lab(one, th), lab(mean, th)
        same += int(np.sum(a == b)); m += len(a)
        flip += int(np.sum(a[1:] != a[:-1])); k += len(a) - 1
    print(f"{name}: 문턱 ±0.03 안 스텝 {100 * near / n:.1f}% | 한 스텝 판정 = 구간 평균 판정 {100 * same / m:.1f}% | 이웃 구간 라벨 바뀜 {100 * flip / k:.1f}%")
print("--- 문제별 값을 단순 평균하면")
for name, ref, L, th in (("기존 24번 층(최댓값)", "max1", 24, (0.2955, 0.4932)), ("새 7번 층(상위5)", "top5", 7, (0.339, 0.443))):
    A, B, C = [], [], []
    for p in probs:
        v = np.load(f"{D}/phi/{p}.npz")[ref][L]
        A.append(100 * np.mean((np.abs(v - th[0]) <= 0.03) | (np.abs(v - th[1]) <= 0.03)))
        one = v[127::128]
        mean = np.array([v[i * 128:(i + 1) * 128].mean() for i in range(len(one))])
        a, b = lab(one, th), lab(mean, th)
        B.append(100 * np.mean(a == b)); C.append(100 * np.mean(a[1:] != a[:-1]))
    print(f"{name}: ±0.03 {np.mean(A):.1f}% | 같은 판정 {np.mean(B):.1f}% | 바뀜 {np.mean(C):.1f}%   (문제별 바뀜 {' '.join(f'{c:.0f}' for c in C)})")
