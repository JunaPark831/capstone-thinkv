"""sweep_bw.csv 에서 (기준, 폭, 층)마다 봉우리 수가 같은 문제 2개 이상 묶음을 모두 뽑는다 → sweep_bw_groups.csv
  spread      = 묶음 안 문제들의 같은 순번 골 위치 (최대 - 최소), 골이 여럿이면 그중 가장 큰 값
  close_n/close_problems = 묶음 안에서 골 위치가 순번마다 모두 TOL 안에 드는 가장 큰 부분 묶음 (2개 미만이면 0)"""
from itertools import combinations

import numpy as np
import pandas as pd

TOL = 0.05


def biggest_close(v, names):
    for r in range(len(v), 1, -1):
        for c in combinations(range(len(v)), r):
            if np.ptp(v[list(c)], 0).max() <= TOL:
                return r, " ".join(names[i] for i in c), " ".join(f"{x:.3f}" for x in v[list(c)].mean(0))
    return 0, "", ""


d = pd.read_csv("sweep_bw.csv", dtype={"problem": str, "valleys": str}).fillna("")
rows = []
for (m, bw, L, n), s in d.groupby(["method", "bw", "layer", "n_peaks"]):
    if len(s) < 2:
        continue
    s = s.sort_values("problem")
    r = dict(method=m, bw=bw, layer=L, n_peaks=n, n_prob=len(s), problems=" ".join(s.problem))
    if n > 1:
        v = np.array([[float(t) for t in x.split()] for x in s.valleys])
        cn, cp, cv = biggest_close(v, list(s.problem))
        r |= dict(spread=round(float(np.ptp(v, 0).max()), 3), valley_mean=" ".join(f"{x:.3f}" for x in v.mean(0)),
                  close_n=cn, close_problems=cp, close_valleys=cv)
    rows.append(r)
g = pd.DataFrame(rows).sort_values(["method", "n_peaks", "n_prob", "spread"], ascending=[True, True, False, True])
g.to_csv("sweep_bw_groups.csv", index=False)
print(len(g), "묶음")
