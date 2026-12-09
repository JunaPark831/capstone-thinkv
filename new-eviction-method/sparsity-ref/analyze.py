"""희소도의 기준을 '최댓값'에서 '상위 5개 평균'으로 바꾸면 어떻게 달라지는지: 숫자를 찍고 그림을 그린다. 모델은 쓰지 않는다.
먼저 collect_rows.py 로 rows/*.npz 를 만들어 둘 것.

  .venv-kvpress/bin/python new-eviction-method/sparsity-ref/analyze.py [--k 5]
희소도 = 창 안의 칸 가운데 (기준 × 1%) 보다 작은 칸의 비율. 기준만 바꾼다: 가장 큰 값 하나 → 가장 큰 k개의 평균.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
TH = np.array([0.2955, 0.4932])            # thinkv/press.py 의 문턱 (최댓값 기준으로 잡은 것): 미만이면 실행, 이상이면 전환
TAU = 128
BLUE, ORANGE, INK, INK2, GRID, GRAY = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#9c9c9c"
plt.rcParams.update({"font.family": "Apple SD Gothic Neo", "axes.unicode_minus": False, "font.size": 10, "text.color": INK,
                 "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                 "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})   # kde.py 도 이 모양을 가져다 쓴다


def phi(rows, ref):
    ok = ~np.isnan(rows)
    with np.errstate(invalid="ignore"):
        p = ((rows < 0.01 * ref[:, None]) & ok).sum(1) / np.maximum(ok.sum(1), 1)
    p[ok.sum(1) < 16] = np.nan             # 맨 앞, 창이 거의 빈 스텝은 뺀다
    return p


def label(v, th):                          # 0 실행 / 1 추론 / 2 전환
    return (v >= th[0]).astype(int) + (v >= th[1]).astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    k = ap.parse_args().k
    data = {}
    for f in sorted((HERE / "rows").glob("*.npz")):
        rows = np.load(f)["rows"]
        top = -np.sort(-np.nan_to_num(rows, nan=-1), axis=1)[:, :k]
        a, b = phi(rows, top[:, 0]), phi(rows, top.mean(1))
        assert np.all((b <= a) | np.isnan(a)), "기준이 작아지면 희소도는 커질 수 없다"
        data[f.stem] = dict(max=a, top=b, ratio=top[:, 0] / top.mean(1))
    assert data, "rows/*.npz 가 없다. collect_rows.py 를 먼저 돌릴 것"

    allmax = np.concatenate([d["max"] for d in data.values()])
    alltop = np.concatenate([d["top"] for d in data.values()])
    ratio = np.concatenate([d["ratio"][~np.isnan(d["max"])] for d in data.values()])
    q = [np.nanmean(allmax < t) for t in TH]
    th_top = np.nanquantile(alltop, q)     # 같은 분위에 놓은 문턱 (유형 비율을 맞춰서 비교하려고)
    print(f"최댓값이 상위 {k}개 평균의 몇 배인가: 중앙값 {np.median(ratio):.2f}, 90분위 {np.percentile(ratio, 90):.2f}, "
          f"2배 넘는 스텝 {100 * np.mean(ratio > 2):.1f}%, 3배 넘는 스텝 {100 * np.mean(ratio > 3):.1f}%, 4배 넘는 스텝 {100 * np.mean(ratio > 4):.2f}%")
    print(f"지금 문턱 {TH} 는 최댓값 기준 분포의 {np.round(q, 3)} 분위. 상위 {k}개 평균 기준에서 같은 분위: {np.round(th_top, 4)}")
    stats = {}
    for name, d in data.items():
        for tag, v, th in (("max", d["max"], TH), ("top", d["top"], th_top)):
            seg = v[:len(v) // TAU * TAU].reshape(-1, TAU)
            one, mean = seg[:, -1], np.nanmean(seg, 1)
            ok = ~np.isnan(one)
            between = 100 * (1 - np.nanmean(np.nanvar(seg, 1)) / np.nanvar(v))
            agree = 100 * np.mean(label(one[ok], th) == label(mean[ok], th))
            raw = [100 * np.mean(label(one[ok], TH) == i) for i in range(3)]
            stats[name, tag] = between
            print(f"  {name} {'최댓값' if tag == 'max' else f'상위{k}':>4s}: 평균 {np.nanmean(v):.3f}, 10~90분위 {np.nanpercentile(v, 10):.3f}~{np.nanpercentile(v, 90):.3f}, "
                  f"스텝 사이 변화 {np.nanmean(np.abs(np.diff(v))):.3f} | 지금 문턱 그대로면 실행/추론/전환 {raw[0]:.0f}/{raw[1]:.0f}/{raw[2]:.0f}% "
                  f"| 한 스텝 유형 = 구간 평균 유형 {agree:.0f}% (문턱을 분위로 맞춘 뒤) | 구간 사이 차이의 몫 {between:.0f}%")
        print(f"  {name} 두 정의의 상관 {np.corrcoef(d['max'][~np.isnan(d['max'])], d['top'][~np.isnan(d['max'])])[0, 1]:.3f}, "
              f"최댓값이 3배 넘게 튄 스텝에서 희소도 {np.nanmean(d['max'][d['ratio'] > 3]):.3f} → {np.nanmean(d['top'][d['ratio'] > 3]):.3f}")

    # ---- 그림
    n = len(data)
    H = 3.3 * n + 3.95                       # 그림 높이(인치). 위 1.6인치는 제목과 설명 세 줄
    fig = plt.figure(figsize=(12.5, H), dpi=160)
    gs = fig.add_gridspec(n + 1, 2, width_ratios=[3.6, 1], height_ratios=[1] * n + [0.85], hspace=0.5, wspace=0.07,
                          left=0.065, right=0.975, top=1 - 1.62 / H, bottom=0.07)
    fig.text(0.065, 1 - 0.32 / H, f"희소도의 기준을 최댓값에서 상위 {k}개 평균으로 바꾸면", fontsize=15, fontweight="bold", va="top")
    fig.text(0.065, 1 - 0.68 / H, f"희소도 = 창 안의 칸 가운데 (기준 × 1%)보다 작은 칸의 비율.  24번 층, 최근 256칸 창,  s1K 문제 {n}개를 다시 흘려 측정.  "
             "굵은 선은 128스텝 평균, 점은 유형 판정에 쓰이는 한 스텝 값", fontsize=9.5, color=INK2, va="top")
    fig.text(0.065, 1 - 0.92 / H, f"점선은 지금 쓰는 문턱 {TH[0]:.2f}과 {TH[1]:.2f} (최댓값 기준으로 잡은 값): 아래는 실행, 사이는 추론, 위는 전환으로 판정한다",
             fontsize=9.5, color=INK2, va="top")
    bins = np.linspace(0, 1, 51)
    for r, (name, d) in enumerate(data.items()):
        ax, hx = fig.add_subplot(gs[r, 0]), fig.add_subplot(gs[r, 1])
        steps = len(d["max"])
        for v, c, lab in ((d["max"], BLUE, "최댓값 기준 (지금)"), (d["top"], ORANGE, f"상위 {k}개 평균 기준")):
            seg = v[:steps // TAU * TAU].reshape(-1, TAU)
            x = np.arange(seg.shape[0]) * TAU + TAU
            ax.plot(x - TAU / 2, np.nanmean(seg, 1), color=c, lw=2, solid_joinstyle="round", label=lab, zorder=3)
            ax.scatter(x, seg[:, -1], s=17, color=c, edgecolor="white", linewidth=0.7, alpha=0.75, zorder=2)
            h, _ = np.histogram(v[~np.isnan(v)], bins=bins)
            hx.step(np.r_[h, h[-1]] / h.sum() * 100, bins, where="pre", color=c, lw=2)
            ax.annotate(lab.split(" (")[0], (x[-1] - TAU / 2, np.nanmean(seg[-1])), xytext=(6, 0), textcoords="offset points", fontsize=8.5, color=INK, va="center",
                        bbox=dict(facecolor="white", edgecolor="none", pad=1.2), zorder=4)
        for a in (ax, hx):
            for t in TH:
                a.axhline(t, color=GRAY, lw=0.9, ls=(0, (4, 3)), zorder=1)
            a.set_ylim(0, 1)
        ax.set_xlim(0, steps * 1.085)
        ax.set_title(f"문제 {name}  ({steps:,}스텝)", loc="left", fontsize=11, fontweight="bold", pad=6)
        ax.set_ylabel("희소도")
        ax.xaxis.set_major_formatter(lambda v, _: f"{int(v):,}")
        hx.set_title("값의 분포", loc="left", fontsize=10, pad=6)
        hx.tick_params(labelleft=False)
        hx.xaxis.set_major_formatter(lambda v, _: f"{v:g}%")
        hx.set_xlim(0, None)
        if r == 0:
            ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(1.0, 1.17), handlelength=1.6)
        if r == n - 1:
            ax.set_xlabel("디코딩 스텝")
            hx.set_xlabel("스텝의 비율")

    ax = fig.add_subplot(gs[n, 0])
    h, e = np.histogram(ratio, bins=np.linspace(1, k, 41))
    ax.bar(e[:-1], h / h.sum() * 100, width=np.diff(e) * 0.86, align="edge", color=GRAY, zorder=2)
    med = np.median(ratio)
    ax.axvline(med, color=INK, lw=1)
    ax.text(med + 0.04, ax.get_ylim()[1] * 0.93, f"중앙값 {med:.2f}배", fontsize=9, va="top")
    ax.text(3.05, ax.get_ylim()[1] * 0.55, f"3배 넘는 스텝 {100 * np.mean(ratio > 3):.1f}%\n4배 넘는 스텝 {100 * np.mean(ratio > 4):.2f}%", fontsize=9, va="top")
    ax.set_title(f"최댓값은 상위 {k}개 평균의 몇 배인가  (1배 = 다섯이 모두 같음, {k}배 = 최댓값 하나가 전부)", loc="left", fontsize=11, fontweight="bold", pad=6)
    ax.set_xlabel(f"최댓값 ÷ 상위 {k}개 평균"), ax.set_ylabel("스텝의 비율")
    ax.set_xlim(1, k), ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}%"), ax.grid(axis="x", visible=False)

    ax = fig.add_subplot(gs[n, 1])
    names = list(data)
    for i, name in enumerate(names):
        for j, (tag, c) in enumerate((("max", BLUE), ("top", ORANGE))):
            v = stats[name, tag]
            ax.bar(i + (j - 0.5) * 0.36, v, width=0.32, color=c, zorder=2)
            ax.text(i + (j - 0.5) * 0.36, v + 1.2, f"{v:.0f}%", ha="center", fontsize=9)
    ax.set_xticks(range(len(names)), [f"문제 {x}" for x in names])
    ax.set_ylim(0, 50), ax.set_yticks([0, 25, 50]), ax.tick_params(labelleft=False), ax.grid(axis="x", visible=False)
    ax.set_title("구간 사이 차이의 몫\n(나머지는 스텝마다의 흔들림)", loc="left", fontsize=10, pad=6)
    out = HERE / f"fig_top{k}_vs_max.png"
    fig.savefig(out, facecolor="white")
    print("그림:", out)


if __name__ == "__main__":
    main()
