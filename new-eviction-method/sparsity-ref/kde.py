"""희소도의 기준(최댓값 / 상위 k개 평균)마다 KDE 를 그리고 봉우리와 골(문턱 후보)을 찾는다. 모델은 쓰지 않는다.
규칙은 지금 문턱을 정할 때 쓴 것 그대로다 (calib/paper_calibration 에서 가져다 쓴다):
  가우시안 KDE(폭 = Scott × 배수, 격자 512칸), 봉우리 = 구역 질량 2% 이상·간격 0.05 이상, 골 = 이웃 봉우리 사이의 최솟값.
먼저 collect_rows.py 로 rows/*.npz 를 만들어 둘 것.

  .venv-kvpress/bin/python new-eviction-method/sparsity-ref/kde.py [--k 5] [--bw 1,0.5]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "calib/paper_calibration"))
from calibrate_paper import XS, kde_density            # noqa: E402
from peaklike import peaks_by_mass, valleys_between    # noqa: E402

from analyze import BLUE, GRAY, GRID, INK, INK2, ORANGE, TH, phi, plt   # noqa: E402

SOURCE = "0012"        # 지금 문턱(0.2955, 0.4932)은 이 문제의 최댓값 기준 곡선(폭 ×1)의 두 골이다


def curve(x, bw):
    d = kde_density(x, bw)
    pk = peaks_by_mass(d, 0.02, 0.05)
    return d, pk, valleys_between(d, pk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--bw", default="1,0.5", help="KDE 폭 배수들. 1 이 캘리브레이션에 쓴 폭")
    a = ap.parse_args()
    k, bws = a.k, [float(b) for b in a.bw.split(",")]
    ks = sorted({1, 2, 3, 5, 10, k})
    data = {}                                           # 문제 → {기준 k → 스텝별 희소도}. k=1 이 최댓값 기준
    for f in sorted((HERE / "rows").glob("*.npz"), key=lambda f: (f.stem != SOURCE, f.stem)):
        rows = np.load(f)["rows"]
        top = -np.sort(-np.nan_to_num(rows, nan=-1), axis=1)[:, :max(ks)]
        data[f.stem] = {kk: (v := phi(rows, top[:, :kk].mean(1)))[np.isfinite(v)].astype(np.float64) for kk in ks}
    assert data, "rows/*.npz 가 없다. collect_rows.py 를 먼저 돌릴 것"
    if SOURCE in data:                                  # 같은 규칙이 맞는지: 지금 문턱이 그대로 다시 나와야 한다
        va = curve(data[SOURCE][1], 1.0)[2]
        assert len(va) == 2 and np.allclose(va, TH, atol=0.005), va

    name_of = lambda kk: "최댓값" if kk == 1 else f"상위 {kk}개 평균"
    for bw in bws:
        print(f"\nKDE 폭 ×{bw:g}: 봉우리 수 (정확히 3개일 때만 골 둘과 그 깊이. 깊이 = 골이 낮은 쪽 봉우리보다 몇 % 낮은가)")
        for kk in ks:
            cells = []
            for name, d in data.items():
                den, pk, va = curve(d[kk], bw)
                c = f"{name}: {len(pk)}개"
                if len(pk) == 3:
                    dep = [100 * (1 - den[np.searchsorted(XS, v)] / min(den[p], den[q])) for v, p, q in zip(va, pk[:-1], pk[1:])]
                    c += f" (골 {va[0]:.3f}, {va[1]:.3f} / 깊이 {dep[0]:.1f}%, {dep[1]:.1f}%)"
                cells.append(c)
            print(f"  {name_of(kk):<9s} " + " | ".join(cells))

    # ---- 그림: 행 = 문제, 열 = KDE 폭
    n, m = len(data), len(bws)
    H = 2.75 * n + 1.75
    fig, axes = plt.subplots(n, m, figsize=(6.3 * m, H), dpi=160, sharex=True, sharey="row", squeeze=False)
    fig.subplots_adjust(left=0.055, right=0.985, top=1 - 1.5 / H, bottom=0.6 / H, hspace=0.34, wspace=0.09)
    fig.text(0.055, 1 - 0.3 / H, f"희소도의 KDE: 기준을 최댓값에서 상위 {k}개 평균으로 바꾸면", fontsize=15, fontweight="bold", va="top")
    fig.text(0.055, 1 - 0.66 / H, "24번 층의 스텝별 희소도.  점 = 봉우리, 곡선 아래 세로선 = 골(문턱 후보).  봉우리와 골은 지금 문턱을 정할 때와 같은 규칙으로 찾았다 (질량 2% 이상, 간격 0.05 이상)",
             fontsize=9.5, color=INK2, va="top")
    fig.text(0.055, 1 - 0.9 / H, f"회색 점선 = 지금 문턱 {TH[0]:.2f}, {TH[1]:.2f}  (문제 {SOURCE}의 최댓값 기준 곡선, 폭 ×1 에서 나온 두 골)", fontsize=9.5, color=INK2, va="top")
    for r, (name, d) in enumerate(data.items()):
        for c, bw in enumerate(bws):
            ax = axes[r, c]
            for kk, col in ((1, BLUE), (k, ORANGE)):
                den, pk, va = curve(d[kk], bw)
                lab = f"{name_of(kk)} 기준: 봉우리 {len(pk)}개" + (", 골 " + " · ".join(f"{v:.2f}" for v in va) if va else ", 골 없음")
                ax.plot(XS, den, color=col, lw=2, label=lab, zorder=3)
                ax.scatter(XS[pk], den[pk], s=38, color=col, edgecolor="white", linewidth=1.4, zorder=4)
                ax.vlines(va, 0, [den[np.searchsorted(XS, v)] for v in va], color=col, lw=1.3, zorder=2)
            for t in TH:
                ax.axvline(t, color=GRAY, lw=0.9, ls=(0, (4, 3)), zorder=1)
            ax.set_xlim(0, 1), ax.set_ylim(0, None)
            ax.set_title(f"문제 {name}" + ("  (지금 문턱이 나온 문제)" if name == SOURCE else "") + f"  ·  KDE 폭 ×{bw:g}"
                         + ("  (캘리브레이션에 쓴 폭)" if bw == 1 and r == 0 else ""), loc="left", fontsize=10.5, fontweight="bold", pad=5)
            ax.legend(loc="upper right", frameon=False, fontsize=8.5, handlelength=1.5, borderaxespad=0.2)
            if c == 0:
                ax.set_ylabel("밀도")
            if r == n - 1:
                ax.set_xlabel("희소도")
    out = HERE / f"fig_kde_top{k}.png"
    fig.savefig(out, facecolor="white")
    print("\n그림:", out)


if __name__ == "__main__":
    main()
