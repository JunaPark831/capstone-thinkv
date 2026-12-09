"""KDE 기초: 숫자 12개짜리 장난감 예로 '희소도 기록 → 개수 세기 → 매끈한 곡선 → 골짜기 = θ' 를 한 단계씩.
사용: .venv-kvpress/bin/python -I .study/kde/kde_basics.py  → .study/kde/kde_basics.png
"""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = ["AppleGothic", "NanumGothic", "DejaVu Sans"]; matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

v = np.array([0.50, 0.53, 0.48, 0.55, 0.22, 0.18, 0.25, 0.20, 0.80, 0.85, 0.78, 0.82])  # 스텝 1~12의 희소도
steps = np.arange(1, len(v) + 1)
XS = np.linspace(0, 1, 501); h = 0.05
hills = np.exp(-0.5 * ((XS[None] - v[:, None]) / h) ** 2)    # 숫자마다 언덕 하나 (꼭대기 높이 1)
curve = hills.sum(0)
pk = find_peaks(curve)[0]
va = [XS[a + np.argmin(curve[a:b + 1])] for a, b in zip(pk[:-1], pk[1:])]
assert len(pk) == 3 and abs(va[0] - 0.35) < 0.02 and abs(va[1] - 0.665) < 0.02, (XS[pk], va)

fig, ax = plt.subplots(4, 1, figsize=(11, 17))

g = ax[0]
g.plot(steps, v, "-o", color="#2f6fed")
for s, y in zip(steps, v):
    g.text(s, y + 0.05, f"{y:.2f}", ha="center", fontsize=10)
g.set(xlabel="스텝 (모델이 토큰을 하나 만들 때마다 1 증가)", ylabel="희소도", ylim=(0, 1.05), xticks=steps)
g.set_title("1단계. 토큰을 하나 만들 때마다 희소도를 한 번 잰다 → 숫자 12개가 생긴다 (논문 그림 3이 이 모양)", loc="left")

g = ax[1]
cnt = {}
for s, y in zip(steps, v):
    b = int(y * 10); k = cnt.get(b, 0); cnt[b] = k + 1
    g.add_patch(plt.Rectangle((b / 10 + 0.005, k), 0.09, 0.92, color="#9db8f5"))
    g.text(b / 10 + 0.05, k + 0.46, f"스텝{s}\n{y:.2f}", ha="center", va="center", fontsize=9)
g.set(xlim=(0, 1), ylim=(0, 5), xticks=np.arange(0, 1.01, 0.1), xlabel="희소도 (0.1 간격 칸)", ylabel="그 칸에 들어간 숫자 개수")
g.grid(axis="x", color="#ccc")
g.set_title("2단계. 시간 순서는 잊고, 12개 숫자를 '값이 얼마인지'로만 칸에 나눠 쌓는다 (= 히스토그램)", loc="left")

g = ax[2]
for i, y in enumerate(v):
    g.plot(XS, hills[i], color="#aaa", lw=1)
g.plot(XS, curve, color="#1f3f9f", lw=2.5, label="회색 언덕 12개를 모두 더한 곡선 = KDE")
g.plot(v, np.zeros(len(v)), "v", color="#2f6fed", ms=8, label="숫자 12개의 위치")
g.set(xlim=(0, 1), ylim=(-0.15, curve.max() * 1.35), xlabel="희소도", ylabel="높이 (클수록 그 근처 값이 많다)")
g.legend(loc="upper right")
g.set_title("3단계. 칸으로 자르는 대신, 숫자마다 그 자리에 작은 언덕(회색)을 하나씩 놓고 전부 더한다", loc="left")

g = ax[3]
g.plot(XS, curve, color="#1f3f9f", lw=2.5)
g.plot(XS[pk], curve[pk], "o", color="#d9630a", ms=10, label="봉우리 = 자주 나온 값")
for i, t in enumerate(va):
    g.axvline(t, color="#1f7a4d", ls="--", lw=2)
    g.text(t, curve.max() * 1.05, f"θ{i + 1} = {t:.2f}", color="#1f7a4d", ha="center", fontsize=12)
for x0, nm, c in [((0 + va[0]) / 2, "Execution", "#2f6fed"), ((va[0] + va[1]) / 2, "Reasoning", "#1f7a4d"), ((va[1] + 1) / 2, "Transition", "#d9630a")]:
    g.text(x0, curve.max() * 0.6, nm, ha="center", fontsize=13, color=c)
g.set(xlim=(0, 1), ylim=(0, curve.max() * 1.15), xlabel="희소도", ylabel="높이")
g.legend(loc="upper right")
g.set_title("4단계. 봉우리 3개 사이의 골짜기 2곳이 경계값 θ1, θ2 → 희소도가 어느 구간이냐로 사고 유형을 정한다", loc="left")

fig.tight_layout()
out = Path(__file__).with_suffix(".png"); fig.savefig(out, dpi=80)
print(out, "봉우리", np.round(XS[pk], 3), "골", np.round(va, 3))
