"""실제 데이터로 KDE 4단계 (kde_basics.png 와 같은 순서·같은 말). 데이터 = 확정 캘리브레이션(문제 0012, 레이어 24, win256_mid@max1).
사용: .venv-kvpress/bin/python -I .study/kde/kde_explainer.py  → .study/kde/kde_explainer.png
"""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = ["AppleGothic", "NanumGothic", "DejaVu Sans"]; matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import numpy as np, torch
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "calib/paper_calibration"))
from calibrate_paper import XS
from peaklike import peaks_by_mass, valleys_between

r = torch.load(ROOT / "calib/sparsity/s1k_llama8b_p15_masked/0012.pt", weights_only=True)
v = r["sparsity"][r["variants"].index("win256_mid@max1"), 24].float().numpy().astype(np.float64)
N = len(v)
d = gaussian_kde(v)(XS)                                   # 숫자마다 언덕 하나, 전부 더함 (면적 1로 맞춤)
pk = peaks_by_mass(d, 0.02, 0.05); va = valleys_between(d, pk)
assert np.allclose(va, [0.29549902, 0.49315068], atol=1e-6), va   # calibration_chosen.json 의 θ

fig, ax = plt.subplots(6, 1, figsize=(11, 26))

g = ax[0]
g.plot(np.arange(1, N + 1), v, lw=0.3, color="#2f6fed")
g.axvspan(1, 30, color="#d9630a", alpha=0.25)
g.set(xlabel="스텝 (모델이 토큰을 하나 만들 때마다 1 증가)", ylabel="희소도", ylim=(0, 1), xlim=(1, N))
g.set_title(f"1단계. 토큰을 하나 만들 때마다 희소도를 잰다 → 숫자 {N:,}개 (너무 많아 선이 빽빽하다. 주황 = 아래 확대 구간)", loc="left")

g = ax[1]
s = np.arange(1, 31)
g.plot(s, v[:30], "-o", color="#2f6fed")
for x, y in zip(s, v[:30]):
    g.text(x, y + 0.04, f"{y:.2f}", ha="center", fontsize=8)
g.set(xlabel="스텝", ylabel="희소도", ylim=(0, 1.05), xticks=s)
g.set_title("1단계 확대: 처음 30스텝. 장난감 예와 달리 값이 스텝마다 위아래로 크게 튄다 (한 높이에 머무는 구간이 없다)", loc="left")

g = ax[2]
cnt, edges, bars = g.hist(v, bins=10, range=(0, 1), color="#9db8f5", edgecolor="white")
for c, e in zip(cnt, edges):
    g.text(e + 0.05, c + 30, f"{int(c):,}개", ha="center", fontsize=10)
g.set(xlim=(0, 1), xticks=np.arange(0, 1.01, 0.1), xlabel="희소도 (0.1 간격 칸)", ylabel="그 칸에 들어간 숫자 개수", ylim=(0, cnt.max() * 1.15))
g.set_title(f"2단계. 시간 순서는 잊고 {N:,}개 숫자를 값으로만 칸에 나눠 센다 (= 히스토그램). 0~0.7에 고르게 퍼져 있다", loc="left")

g = ax[3]
g.hist(v, bins=50, range=(0, 1), density=True, color="#9db8f5", label="히스토그램 (칸을 0.02로 잘게)")
g.plot(XS, d, color="#1f3f9f", lw=2.5, label=f"KDE = 숫자 {N:,}개마다 언덕을 놓고 모두 더한 곡선")
g.set(xlim=(0, 1), xlabel="희소도", ylabel="높이 (클수록 그 근처 값이 많다)")
g.legend(loc="upper right")
g.set_title("3단계. 숫자마다 그 자리에 작은 언덕을 놓고 전부 더한다 → 막대를 매끈하게 이은 곡선이 된다", loc="left")

g = ax[4]
g.plot(XS, d, color="#1f3f9f", lw=2.5)
g.plot(XS[pk], d[pk], "o", color="#d9630a", ms=10, label="봉우리 (규칙으로 찾은 것)")
for i, t in enumerate(va):
    g.axvline(t, color="#1f7a4d", ls="--", lw=2)
    g.text(t, d.max() * 1.05, f"θ{i + 1} = {t:.3f}", color="#1f7a4d", ha="center", fontsize=12)
for x0, nm, c in [(va[0] / 2, "Execution", "#2f6fed"), ((va[0] + va[1]) / 2, "Reasoning", "#1f7a4d"), ((va[1] + 1) / 2, "Transition", "#d9630a")]:
    g.text(x0, d.max() * 0.4, nm, ha="center", fontsize=13, color=c)
g.set(xlim=(0, 1), ylim=(0, d.max() * 1.15), xlabel="희소도", ylabel="높이")
g.legend(loc="upper right")
g.set_title("4단계. 봉우리 사이 골짜기 = θ. 장난감 예와 달리 골짜기가 거의 파이지 않았다 (넓은 언덕 위의 작은 요철)", loc="left")
g = ax[5]
g.plot(XS, d, color="#1f3f9f", lw=2.5)
g.plot(XS[pk], d[pk], "o", color="#d9630a", ms=10)
for i, t in enumerate(va):
    g.axvline(t, color="#1f7a4d", ls="--", lw=2)
    g.text(t, 1.47, f"θ{i + 1}", color="#1f7a4d", ha="center", fontsize=12)
g.set(xlim=(0.15, 0.7), ylim=(1.25, 1.5), xlabel="희소도", ylabel="높이")
g.set_title("4단계 확대 (높이 1.25~1.5만): 골짜기가 옆 봉우리보다 겨우 0.004(θ1), 0.02(θ2) 낮다", loc="left")

fig.tight_layout()
out = Path(__file__).with_suffix(".png"); fig.savefig(out, dpi=80)
print(out, "봉우리", [round(float(XS[i]), 3) for i in pk], "골", [round(t, 3) for t in va])
