"""R(추론)/E(실행)/T(전환) 비율: 후보(상위 5개 평균, 7번 층, 0.339·0.443) vs 지금(최댓값, 24번 층, 0.2955·0.4932).
세 가지로 센다: 모든 스텝 / 128스텝마다 구간 끝 한 스텝 값 (thinkv/press.py 가 지금 하는 판정) / 128스텝 평균.
  .venv-kvpress/bin/python new-eviction-method/sparsity-ref/ret_dist.py"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TAU = 128
SETS = {"후보": ("top5", 7, (0.339, 0.443)), "지금": ("max1", 24, (0.2955, 0.4932))}


def ret(v, th):                          # 반환: R, E, T (%)
    e = np.mean(v < th[0]); t = np.mean(v >= th[1])
    return 100 * (1 - e - t), 100 * e, 100 * t


probs = sorted(f.stem for f in (HERE / "phi").glob("*.npz"))
for name, (m, L, th) in SETS.items():
    print(f"\n{name}: {m}, {L}번 층, 문턱 {th}    R / E / T (%)")
    print(f"  {'문제':6s} {'모든 스텝':>18s} {'128마다 한 스텝':>20s} {'128스텝 평균':>18s}  구간수")
    acc = {k: [] for k in ("all", "one", "mean")}
    for p in probs + ["전체"]:
        if p == "전체":
            vs = acc
        else:
            v = np.load(HERE / "phi" / f"{p}.npz")[m][L]
            seg = v[:len(v) // TAU * TAU].reshape(-1, TAU)
            vs = dict(all=v[np.isfinite(v)], one=seg[:, -1][np.isfinite(seg[:, -1])], mean=np.nanmean(seg, 1))
            for k in acc:
                acc[k].append(vs[k])
        vs = {k: np.concatenate(x) if isinstance(x, list) else x for k, x in vs.items()}
        cell = lambda x: "{:5.1f} /{:5.1f} /{:5.1f}".format(*ret(x, th))
        print(f"  {p:6s} {cell(vs['all']):>18s} {cell(vs['one']):>20s} {cell(vs['mean']):>18s}  {len(vs['one'])}")
