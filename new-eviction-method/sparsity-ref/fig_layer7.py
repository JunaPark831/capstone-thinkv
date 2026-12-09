"""문턱 후보 확인: 상위 5개 평균 기준, 7번 층. 폭 0.52 에서 5문제의 골이 0.339·0.443 으로 모였다 (sweep_bw_groups.csv).
위 3×3: 문제마다 KDE(폭 0.52)와 봉우리·골.  아래: 폭 0.47~0.60 에서 문제별 골 위치 (봉우리 3개인 경우만).
  .venv-kvpress/bin/python new-eviction-method/sparsity-ref/fig_layer7.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "calib/paper_calibration"))
from calibrate_paper import XS, kde_density            # noqa: E402
from peaklike import peaks_by_mass, valleys_between    # noqa: E402

from analyze import BLUE, GRAY, INK2, ORANGE, plt      # noqa: E402

LAYER, BW, CAND = 7, 0.52, (0.339, 0.443)
probs = sorted(f.stem for f in (HERE / "phi").glob("*.npz"))
x = {p: (v := np.load(HERE / "phi" / f"{p}.npz")["top5"][LAYER].astype(np.float64))[np.isfinite(v)] for p in probs}

fig = plt.figure(figsize=(13, 13.2), dpi=160)
gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1, 1.25], hspace=0.42, wspace=0.12, left=0.06, right=0.985, top=0.88, bottom=0.05)
fig.text(0.06, 0.965, f"문턱 후보 확인: 상위 5개 평균 기준, {LAYER}번 층, KDE 폭 ×{BW}", fontsize=15, fontweight="bold", va="top")
fig.text(0.06, 0.94, f"회색 점선 = 후보 문턱 {CAND[0]}, {CAND[1]}  (폭 ×{BW}에서 골이 0.05 안에 모인 5문제의 평균).  점 = 봉우리, 파란 세로선 = 그 문제의 골.  깊이 = 골이 낮은 쪽 봉우리보다 몇 % 낮은가",
         fontsize=9.5, color=INK2, va="top")
fig.text(0.06, 0.922, "봉우리는 기존 캘리브레이션과 같은 규칙으로 찾았다 (구역 질량 2% 이상, 간격 0.05 이상).  제목 끝 = 후보 문턱으로 나눈 스텝 비율 (실행 / 추론 / 전환)",
         fontsize=9.5, color=INK2, va="top")
print(f"후보 문턱 {CAND}로 나눈 스텝 비율 (실행 / 추론 / 전환), 폭 ×{BW}의 봉우리 수와 골")
for i, p in enumerate(probs):
    ax = fig.add_subplot(gs[i // 3, i % 3])
    d = kde_density(x[p], BW)
    pk = peaks_by_mass(d, 0.02, 0.05)
    va = valleys_between(d, pk)
    fr = np.histogram(x[p], [-1, *CAND, 2])[0] / len(x[p]) * 100
    ax.plot(XS, d, color=BLUE, lw=2, zorder=3)
    ax.scatter(XS[pk], d[pk], s=38, color=BLUE, edgecolor="white", linewidth=1.4, zorder=4)
    ax.vlines(va, 0, [d[np.searchsorted(XS, v)] for v in va], color=BLUE, lw=1.3, zorder=2)
    for t in CAND:
        ax.axvline(t, color=GRAY, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.set_xlim(0, 1), ax.set_ylim(0, None)
    ax.set_title(f"문제 {p}  ·  봉우리 {len(pk)}개  ·  {fr[0]:.0f} / {fr[1]:.0f} / {fr[2]:.0f}%", loc="left", fontsize=10.5, fontweight="bold", pad=5)
    dep = [100 * (1 - d[np.searchsorted(XS, v)] / min(d[a], d[b])) for v, a, b in zip(va, pk[:-1], pk[1:])]
    ax.text(0.98, 0.10, "골 " + (" · ".join(f"{v:.3f} (깊이 {e:.1f}%)" for v, e in zip(va, dep)) if va else "없음"), transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=INK2, bbox=dict(fc="white", ec="none", pad=1.5), zorder=5)
    if i % 3 == 0:
        ax.set_ylabel("밀도")
    print(f"  {p}: {fr[0]:4.1f} / {fr[1]:4.1f} / {fr[2]:4.1f}%  | 봉우리 {len(pk)}, 골 {['%.3f' % v for v in va]}, 깊이 {['%.1f%%' % e for e in dep]}")

# 아래: 폭에 따라 골 위치가 어떻게 움직이나 (봉우리 3개인 문제만)
s = pd.read_csv(HERE / "sweep_bw.csv", dtype={"problem": str, "valleys": str})
s = s[(s.method == "top5") & (s.layer == LAYER) & (s.n_peaks == 3) & s.bw.between(0.40, 0.70)]
ax = fig.add_subplot(gs[3, :])
for j, col, name in ((0, BLUE, "아래쪽 골 (실행 | 추론)"), (1, ORANGE, "위쪽 골 (추론 | 전환)")):
    v = s.valleys.str.split().str[j].astype(float)
    ax.scatter(s.bw, v, s=16, color=col, alpha=0.55, edgecolor="none", label=name, zorder=3)
for t in CAND:
    ax.axhline(t, color=GRAY, lw=0.9, ls=(0, (4, 3)), zorder=1)
ax.axvline(BW, color=INK2, lw=0.8, zorder=1)
cnt = s.groupby("bw").size()
for bw, n in cnt.items():
    ax.text(bw, 0.62, str(n), ha="center", fontsize=7.5, color=INK2)
ax.text(0.70, 0.655, "그 폭에서 봉우리 3개인 문제 수 (9문제 중)", fontsize=8.5, color=INK2)
ax.set_xlim(0.395, 0.705), ax.set_ylim(0.1, 0.68), ax.invert_xaxis()
ax.set_xlabel("KDE 폭 배수 (왼쪽이 넓음)"), ax.set_ylabel("골 위치 (희소도)")
ax.set_title("폭을 바꾸면 골이 어디로 가나: 봉우리가 3개인 문제의 두 골, 점 하나 = 한 문제·한 폭", loc="left", fontsize=10.5, fontweight="bold", pad=5)
ax.legend(loc="lower left", frameon=False, fontsize=9)
out = HERE / "fig_layer7_top5.png"
fig.savefig(out, facecolor="white")
print("그림:", out)
