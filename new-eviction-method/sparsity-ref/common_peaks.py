"""sweep_*.csv 에서 '모든 문제의 봉우리 수가 같은' (기준, 층, 폭)을 찾는다. 봉우리 수 3·4·5만.
없으면 (기준, 층, 봉우리 수)마다 같은 수가 나온 문제가 가장 많았던 폭과 그 문제 수를 보인다.
  .venv-kvpress/bin/python new-eviction-method/sparsity-ref/common_peaks.py sweep_full.csv"""
import sys

import numpy as np
import pandas as pd

d = pd.read_csv(sys.argv[1], dtype={"problem": str, "valleys": str}).fillna("")
P = d.problem.nunique()
print(f"{sys.argv[1]}: 문제 {P}개, 폭 {d.bw.max()}…{d.bw.min()} ({d.bw.nunique()}개), 층 {d.layer.nunique()}개")
for m, g in d.groupby("method"):
    print(f"\n== {m}")
    hits = []
    for (L, bw), s in g.groupby(["layer", "bw"]):
        ks = s.n_peaks.unique()
        if len(ks) == 1 and ks[0] in (3, 4, 5):
            v = np.array([[float(t) for t in x.split()] for x in s.valleys])
            hits.append((L, bw, ks[0], " ".join(f"{a:.3f}" for a in v.mean(0)), round(float(np.ptp(v, 0).max()), 3)))
    if hits:
        print(f"  모든 {P}문제가 같은 봉우리 수 (3~5개): {len(hits)}곳")
        for L, bw, k, vm, sp in hits:
            print(f"    층 {L:2d}  폭 {bw:.2f}  봉우리 {k}개  골 평균 {vm}  (골 위치 최대-최소 {sp})")
    else:
        print(f"  모든 {P}문제가 같은 봉우리 수(3~5개)인 곳: 없음")
    best = (g[g.n_peaks.isin([3, 4, 5])].groupby(["layer", "bw", "n_peaks"]).size().rename("n").reset_index())
    top = best.sort_values("n", ascending=False).groupby("n_peaks").head(5)
    print("  봉우리 수별로 같은 수가 나온 문제가 가장 많았던 (층, 폭):")
    for _, r in top.sort_values(["n_peaks", "n"], ascending=[True, False]).iterrows():
        print(f"    봉우리 {int(r.n_peaks)}개: 층 {int(r.layer):2d} 폭 {r.bw:.2f} → {int(r.n)}/{P}문제")
