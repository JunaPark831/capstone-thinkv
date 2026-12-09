"""저장해 둔 24번 층 어텐션 행(무압축, s1K 세 문제, 최근 256칸 창)으로: '봤다'(창 최댓값의 1% 이상) 비율이 거리에 따라 어떻게 변하는지,
구간(같은 유형 128토큰 = 세 스텝에 하나꼴)을 처음 줄일 때(128→91) 점수 규칙별로 누가 빠지는지."""
from pathlib import Path
import numpy as np

W = 248
res = {}
for pid in ("0003", "0006", "0012"):
    rows = np.load(Path(__file__).resolve().parents[1] / "rows" / f"{pid}.npz")["rows"]          # [스텝, 248], 열 j = 거리 255-j
    T = rows.shape[0]
    seen = rows >= 0.01 * np.nanmax(rows, 1, keepdims=True)                             # NaN 은 False
    valid = ~np.isnan(rows)
    d = 255 - np.arange(W)
    p = np.array([seen[:, j][valid[:, j]].mean() for j in range(W)])                    # 거리별 본 비율
    res[pid] = dict(T=T, p=p, d=d)
    # 토큰 i(생성 순번)가 거리 dd 에서 보였는지: seen[i+dd, 255-dd]
    S = np.zeros((T, 256), bool)
    for dd in range(8, 256):
        n = T - dd
        if n > 0:
            S[:n, dd] = seen[dd:, 255 - dd] & valid[dd:, 255 - dd]
    C = S.cumsum(1)                                                                      # C[i, a] = 나이 a 까지 본 횟수 (창 밖은 0 으로 침 = 오래된 토큰 쪽에 불리한 가정)
    out = []
    rng = np.random.default_rng(0)
    for delta in (0, 100, 300):
        fy_count, fy_rate, fo_rate, corr_c, corr_r = [], [], [], [], []
        for g0 in range(600, T - 400 - delta - 260, 97):
            idx = g0 + 3 * np.arange(128)                                               # 구간의 토큰 (오래된 것부터)
            now = idx[-1] + 2 + delta                                                   # 구간이 닫히고 delta 스텝 뒤 첫 줄이기
            age = now - idx
            a = np.minimum(age, 255)
            cnt = C[idx, a].astype(float)
            exp_ = np.maximum(a - 7, 0)                                                  # 셀 수 있었던 스텝 수 (창 안)
            rate = (cnt + 1) / (exp_ + 1)
            young = set(range(128 - 37, 128))
            old = set(range(37))
            drop_c = set(np.lexsort((np.arange(128), cnt))[:37].tolist())               # 점수 낮은 37개 (동점이면 오래된 것부터 버림)
            drop_r = set(np.lexsort((np.arange(128), rate))[:37].tolist())
            fy_count.append(len(drop_c & young) / 37)
            fy_rate.append(len(drop_r & young) / 37)
            fo_rate.append(len(drop_r & old) / 37)
        out.append((delta, np.mean(fy_count), np.mean(fy_rate), np.mean(fo_rate), len(fy_count)))
    res[pid]["sim"] = out
    res[pid]["C255"] = (C[:T - 255, 255].mean(), C[:T - 255, 255].std(), C[:T - 255, 100].mean(), C[:T - 255, 100].std())
for pid, r in res.items():
    p, d = r["p"], r["d"]
    f = lambda a, b: p[(d >= a) & (d <= b)].mean()
    print(f"{pid}: 스텝 {r['T']} | 거리별 '봤다' 비율  8~15: {f(8,15):.2f}  16~31: {f(16,31):.2f}  32~63: {f(32,63):.2f}  64~127: {f(64,127):.2f}  128~255: {f(128,255):.2f}")
    print(f"      나이 100 까지 본 횟수 평균 {r['C255'][2]:.0f} ± {r['C255'][3]:.0f} | 나이 255 까지 {r['C255'][0]:.0f} ± {r['C255'][1]:.0f}")
    for delta, a, b, c, n in r["sim"]:
        print(f"      닫히고 {delta:3d}스텝 뒤 첫 줄이기(128→91, 구간 {n}개 평균): 버려진 37개 중 '가장 새 37개' 비율  횟수 그대로 {a:.0%} | 나이 보정 {b:.0%} (가장 오래된 37개 {c:.0%})  [무작위면 29%]")
