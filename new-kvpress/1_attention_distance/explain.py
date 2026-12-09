"""어텐션 거리로 추론·실행·전환을 나눈 방법을 단계별 그림으로 (실제 데이터).
사용: .venv-kvpress/bin/python -I new-kvpress/1_attention_distance/explain.py  → 같은 폴더의 explain.png
- 2~5단계: 64번을 압축 없이 푼 풀이의 토큰별 값(data_aime)에 press.py 의 규칙을 그대로 적용
  (압축하며 푼 실행은 토큰별 값을 저장하지 않아서 이 풀이로 보여 준다)
- 6·7번 그림: 압축하며 푼 실제 실행(solve_calaime.jsonl)의 구간값과 라벨
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = ["AppleGothic", "NanumGothic", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle

HERE = Path(__file__).resolve().parent
TAU, LAYER, ORDER = 128, 31, "TER"                       # ORDER: 낮음 · 중간 · 높음 등급이 받는 유형 (64번을 뺀 AIME 7문제 기준)
COL = {"R": "#2a78d6", "E": "#1baf7a", "T": "#eb6834"}   # 색각 이상에서도 구분되는 조합 (검사 통과)
KO = {"R": "추론", "E": "실행", "T": "전환"}
INK, INK2, GRID, BG, MUTE = "#0b0b0b", "#52514e", "#e3e2dc", "#fcfcfb", "#b9b8b0"


def labels_by_rule(v):
    """press.py NewPress._label 과 같은 규칙. 반환: 구간별 라벨(첫 구간은 추론), 구간별 경계 두 개."""
    n = len(v) // TAU
    labs, cuts = ["R"], [(np.nan, np.nan)]
    for m in range(2, n + 1):
        a = (m - 2) * TAU
        x = v[:a + TAU]
        q = np.quantile(x, [1 / 3, 2 / 3])
        labs.append(ORDER[np.bincount(np.digitize(x[a:], q), minlength=3).argmax()])
        cuts.append(tuple(q))
    return labs, np.array(cuts)


def proposed(b, lo=0.1, hi=0.3, win=20):
    """제안 규칙: 구간값을 최근 win 구간 안에서 순위 매겨 하위 10% 전환, 다음 20% 실행, 나머지 추론."""
    return [ORDER[int(np.digitize(b[i], np.quantile(b[max(0, i + 1 - win):i + 1], [lo, hi])))] for i in range(len(b))]


def strip(ax, labs, y, h=0.8, x0=1, gap=0.0):
    ax.bar(np.arange(len(labs)) + x0, h, bottom=y, width=1.0, color=[COL[l] for l in labs], edgecolor=BG if gap else "none", linewidth=gap, align="center")


def style(ax, title, sub=""):
    ax.set_facecolor(BG)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTE)
    ax.tick_params(colors=INK2, labelsize=10)
    ax.set_title(title + ("\n" + sub if sub else ""), loc="left", fontsize=13, color=INK, linespacing=1.5, pad=10)


def type_legend(ax, loc="upper right", extra=()):
    ax.legend(handles=[Patch(color=COL[t], label=KO[t]) for t in "RET"] + list(extra), loc=loc, frameon=False, fontsize=10, ncol=3 + len(extra))


def share(labs):
    return " · ".join(f"{KO[t]} {labs.count(t) / len(labs):.0%}" for t in "RET")


rec = torch.load(HERE / "data_aime/aime2024_64.pt", weights_only=True)
v = rec["values"][rec["channels"].index("recent64"), LAYER].float().numpy().astype(np.float64)
labs, cuts = labels_by_rule(v)
nb = len(labs)
blk = v[:nb * TAU].reshape(nb, TAU)
# 설명에 쓸 구간: 다수 등급이 45~70%인 첫 구간 (너무 뻔하지도, 박빙이지도 않은 것)
for k in range(12, nb - 1):
    g = np.digitize(blk[k], cuts[k + 1])
    if 0.45 <= np.bincount(g, minlength=3).max() / TAU <= 0.70:
        break
q = cuts[k + 1]
cnt = np.bincount(g, minlength=3)
runs = {r["seed"]: r for r in map(json.loads, open(HERE / "solve_calaime.jsonl")) if r["id"] == "aime2024/64"}

fig = plt.figure(figsize=(12.5, 33), facecolor=BG)
gs = fig.add_gridspec(7, 1, height_ratios=[1.15, 1.5, 1.7, 1.7, 2.0, 1.5, 2.3], hspace=0.66, left=0.075, right=0.975, top=0.955, bottom=0.022)
fig.suptitle("어텐션 거리로 추론 · 실행 · 전환을 나눈 방법", x=0.075, ha="left", fontsize=18, color=INK, y=0.985)

# ── 1단계 (개념도)
ax = fig.add_subplot(gs[0])
style(ax, "1단계. 토큰을 하나 만들 때마다, 모델이 앞의 어디를 보는지 잰다",
      "값 = 최근 64토큰이 받은 주목 ÷ (전체 − 첫 토큰이 받은 주목).  레이어 31, 헤드 평균.  아래 숫자는 설명용 예시")
ax.set_xlim(0, 100); ax.set_ylim(-1.2, 10.5); ax.axis("off")
boxes = [(0, 6, "첫 토큰", "#e6e5e0", INK), (6.6, 62, "문제 본문 + 앞에서 쓴 풀이 (오래된 토큰 수천 개)", "#e6e5e0", INK),
         (69.2, 18, "최근 64토큰", INK2, "white"), (90.5, 9, "지금 만드는\n토큰", BG, INK)]
for x, w, t, c, tc in boxes:
    ax.add_patch(Rectangle((x, 3.2), w, 2.2, facecolor=c, edgecolor=INK2 if c == BG else "none", linewidth=1.5))
    ax.text(x + w / 2, 4.3, t, ha="center", va="center", fontsize=10.5, color=tc)
for x, s, rad, ha in [(3, "받은 주목 0.40 (계산에서 뺀다)", 0.13, "left"), (37.5, "받은 주목 0.27", 0.17, "center"), (78.2, "받은 주목 0.33", 0.42, "center")]:
    ax.add_patch(FancyArrowPatch((95, 5.5), (x, 5.5), connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=13, color=INK2, linewidth=1.2, clip_on=False))
    ax.text(0 if ha == "left" else x, 2.3, s, ha=ha, va="center", fontsize=11, color=INK)
ax.text(0, 0.1, "값 = 0.33 ÷ (0.27 + 0.33) = 0.55", fontsize=13, color=INK, va="center")
ax.text(42, 0.1, "값이 높다 = 방금 쓴 것만 보고 있다          값이 낮다 = 멀리 앞을 돌아보고 있다", fontsize=11.5, color=INK2, va="center")

# ── 2단계
ax = fig.add_subplot(gs[1])
style(ax, f"2단계. 풀이 전체에서 토큰마다 이 값이 하나씩 나온다 (숫자 {len(v):,}개)",
      "실제 데이터: 64번을 압축 없이 푼 풀이.  세로 눈금선 = 128토큰 구간의 경계.  회색 띠 = 4단계에서 확대해 볼 구간")
ax.vlines(np.arange(0, nb + 1) * TAU, 0, 1, color=GRID, linewidth=0.6)
ax.axvspan(k * TAU, (k + 1) * TAU, color=MUTE, alpha=0.45, linewidth=0)
ax.plot(np.arange(len(v)), v, color=INK2, linewidth=0.5)
ax.set(xlim=(0, len(v)), ylim=(0, 1), xlabel="토큰 번호 (풀이를 쓰는 순서)", ylabel="값")

# ── 3단계
ax = fig.add_subplot(gs[2])
hist = v[:(k + 1) * TAU]
style(ax, "3단계. 지금까지 나온 값을 크기순으로 세워 3등분한다 → 낮음 · 중간 · 높음",
      f"{k + 1}번째 구간이 끝난 시점: 그때까지의 값 {len(hist):,}개.  경계 두 개는 고정된 숫자가 아니라 구간이 끝날 때마다 다시 계산된다")
edges = np.linspace(0.3, 1.0, 71)
h, _ = np.histogram(hist, edges)
mid = (edges[:-1] + edges[1:]) / 2
ax.bar(mid, h, width=(edges[1] - edges[0]) * 0.86, color=[COL[ORDER[i]] for i in np.digitize(mid, q)])
for x, nm in zip(q, ("아래 1/3 경계", "위 1/3 경계")):
    ax.axvline(x, color=INK, linewidth=1.3, linestyle=(0, (4, 3)))
    ax.text(x, h.max() * 1.12, f"{nm}\n{x:.3f}", ha="center", va="bottom", fontsize=10.5, color=INK, bbox=dict(facecolor=BG, edgecolor="none", pad=2))
for x, t, nm in [((0.3 + q[0]) / 2 - 0.03, "T", "낮음"), (q.mean(), "E", "중간"), (q[1] + 0.09, "R", "높음")]:
    ax.text(x, h.max() * 0.72 if t != "E" else h.max() * 0.3, f"{nm}\n= {KO[t]}", ha="center", va="center", fontsize=12, color=INK,
            bbox=dict(facecolor=BG, edgecolor=COL[t], linewidth=2, boxstyle="round,pad=0.35"))
ax.set(xlim=(0.3, 1.0), ylim=(0, h.max() * 1.42), xlabel="값", ylabel="그 값이 나온 토큰 수")
type_legend(ax)

# ── 4단계
ax = fig.add_subplot(gs[3])
win = max("TER", key=lambda t: cnt["TER".index(t)])
style(ax, "4단계. 직전 128토큰을 하나씩 등급 매기고, 가장 많은 등급이 구간의 유형이 된다",
      f"{k + 1}번째 구간 확대:  " + " · ".join(f"{nm} {c}개" for nm, c in zip(("낮음", "중간", "높음"), cnt))
      + f"  →  가장 많은 것은 {('낮음', '중간', '높음')['TER'.index(win)]}  →  다음 구간({k + 2}번째)을 '{KO[win]}'으로 취급한다")
xs = np.arange(k * TAU, (k + 1) * TAU)
ax.axhspan(0, q[0], color=COL["T"], alpha=0.10, linewidth=0); ax.axhspan(q[0], q[1], color=COL["E"], alpha=0.10, linewidth=0)
ax.axhspan(q[1], 1, color=COL["R"], alpha=0.10, linewidth=0)
ax.hlines(q, xs[0] - 1, xs[-1] + 1, color=INK, linewidth=1.3, linestyle=(0, (4, 3)))
ax.plot(xs, blk[k], color=MUTE, linewidth=0.8, zorder=1)
ax.scatter(xs, blk[k], s=34, color=[COL[ORDER[i]] for i in g], edgecolor=BG, linewidth=0.8, zorder=2)
lo, hi = min(blk[k].min(), q[0]) - 0.04, max(blk[k].max(), q[1]) + 0.07
ax.set(xlim=(xs[0] - 1, xs[-1] + 1), ylim=(lo, hi), xlabel="토큰 번호", ylabel="값")
type_legend(ax)

# ── 5단계
ax = fig.add_subplot(gs[4])
style(ax, "5단계. 구간마다 되풀이하면 풀이 전체의 유형이 나온다",
      f"같은 풀이의 구간 {nb}개.  선 = 구간 평균값, 점선 = 그 시점의 경계 두 개, 아래 띠 = 각 구간이 받은 유형\n"
      f"압축 없는 풀이에서는 글이 길어질수록 값이 내려가서 대부분 '낮음 = 전환'이 된다  ({share(labs)})")
m = np.arange(1, nb + 1)
ax.plot(m[:-1] + 1, blk.mean(1)[:-1], color=INK2, linewidth=1.6, marker="o", markersize=4, label="직전 구간의 평균값")
ax.step(m, cuts[:, 0], where="mid", color=INK, linewidth=1.1, linestyle=(0, (4, 3)), label="경계 (그때까지의 3등분)")
ax.step(m, cuts[:, 1], where="mid", color=INK, linewidth=1.1, linestyle=(0, (4, 3)))
y0 = np.nanmin(cuts) - 0.14
strip(ax, labs, y0, h=0.035, gap=0.6)
ax.text(nb + 0.9, y0 + 0.017, "유형", fontsize=10.5, color=INK2, va="center")
ax.set(xlim=(0.4, nb + 2.6), ylim=(y0 - 0.01, blk.mean(1).max() + 0.03), xlabel="구간 번호 (한 구간 = 128토큰)", ylabel="값")
type_legend(ax, extra=ax.get_legend_handles_labels()[0])

# ── 실제 압축 실행
ax = fig.add_subplot(gs[5])
style(ax, "실제 결과: 이 규칙으로 압축하며 64번을 세 번 풀었을 때 구간마다 붙은 유형",
      "뒤로 갈수록 한 유형이 길게 이어진다.  경계를 풀이 전체로 잡기 때문에, 값이 천천히 오르내리면 긴 구간이 통째로 한 유형이 된다")
for i, s in enumerate((0, 1, 2)):
    r = runs[s]
    strip(ax, list(r["labels"]), 2 - i + 0.1)
    ax.text(-3, 2 - i + 0.5, f"시드 {s}\n{'정답' if r['correct'] else '오답'}", ha="right", va="center", fontsize=10.5, color=INK)
    ax.text(len(r["labels"]) + 2, 2 - i + 0.5, share(list(r["labels"])), ha="left", va="center", fontsize=9.5, color=INK2)
ax.set(xlim=(-18, 330), ylim=(-0.05, 3.05), xlabel="구간 번호", yticks=[])
ax.spines["left"].set_visible(False)
type_legend(ax, loc="upper right")

# ── 제안
ax = fig.add_subplot(gs[6])
r = runs[1]
b = np.array(r["phi_block"][1:], float)
old, new = list(r["labels"][1:]), proposed(b)
style(ax, "제안: 경계를 '최근 20구간' 안에서만 잡고, 비율을 추론 70 · 실행 20 · 전환 10으로 맞춘다",
      "시드 1 실행의 구간값(선)에 규칙만 바꿔 대 본 모의.  실제로 풀면 버리는 것이 달라져 값도 달라지므로, 풀어 봐야 확인된다")
x = np.arange(2, len(b) + 2)
ax.plot(x, b, color=INK2, linewidth=1.2, label="구간 평균값 (실제 실행)")
y0 = b.min() - 0.095
strip(ax, old, y0 + 0.036, h=0.026, x0=2); strip(ax, new, y0, h=0.026, x0=2)
ax.text(0, y0 + 0.049, "지금 규칙", ha="right", va="center", fontsize=10.5, color=INK)
ax.text(0, y0 + 0.013, "제안 규칙", ha="right", va="center", fontsize=10.5, color=INK)
ax.text(len(b) + 3, y0 + 0.049, share(old), ha="left", va="center", fontsize=9.5, color=INK2)
ax.text(len(b) + 3, y0 + 0.013, share(new), ha="left", va="center", fontsize=9.5, color=INK2)
ax.set(xlim=(-30, 330), ylim=(y0 - 0.008, b.max() + 0.03), xlabel="구간 번호", ylabel="값")
ax.set_yticks([t for t in ax.get_yticks() if b.min() - 0.01 <= t <= b.max() + 0.03])
type_legend(ax, loc="upper left", extra=ax.get_legend_handles_labels()[0])

out = HERE / "explain.png"
fig.savefig(out, dpi=100, facecolor=BG)
print(out, f"\n설명 구간 {k + 1}번째: 경계 {q.round(3)}, 낮음·중간·높음 {cnt} → {KO[win]}",
      f"\n압축 없는 풀이 유형 비율: {share(labs)}\n시드 1 지금 규칙: {share(old)}\n시드 1 제안 규칙(모의): {share(new)}")
