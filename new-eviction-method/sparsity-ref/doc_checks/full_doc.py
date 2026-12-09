import glob, os
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
probs = sorted(os.path.basename(f)[:-4] for f in glob.glob(D + "/phi_full/*.npz"))
th = (0.2031, 0.3965)
allx = []
print("전체 문맥(full_mid) 31번 층")
for p in probs:
    v = np.load(f"{D}/phi_full/{p}.npz")["full_mid"][31]
    n = len(v)
    a, b, c = v[: n // 10], v[n // 10: n // 2], v[n // 2:]
    x = v[127::128]; x = x[np.isfinite(x)]; allx.append(x)
    low = np.where(v < th[1])[0]
    print(f"  {p} 스텝 {n:6d} 중앙값 앞10% {np.nanmedian(a):.3f} / 10~50% {np.nanmedian(b):.3f} / 뒤 절반 {np.nanmedian(c):.3f} | T {100 * np.mean(x >= th[1]):.0f}% | 0.396 미만 스텝 중 첫 2000스텝 {100 * np.mean(low < 2000):.1f}% | NaN {int(np.isnan(v).sum())}")
x = np.concatenate(allx)
print("  합산 R/E/T %.1f/%.1f/%.1f" % (100 * np.mean((x >= th[0]) & (x < th[1])), 100 * np.mean(x < th[0]), 100 * np.mean(x >= th[1])))
for bw, t in ((0.71, (0.4231, 0.6776)), (0.49, (0.4650, 0.7077))):
    xs, early = [], []
    for p in probs:
        v = np.load(f"{D}/phi_full/{p}.npz")["full_nosink"][24]
        x = v[127::128]; xs.append(x[np.isfinite(x)])
        low = np.where(v < t[0])[0]
        early.append(100 * np.mean(low < 2000) if len(low) else float("nan"))
    x = np.concatenate(xs)
    print(f"full_nosink 24번 층 문턱 {t}: R/E/T %.0f/%.0f/%.0f | 첫 문턱 미만 스텝 중 첫 2000스텝(문제별) %s" % (100 * np.mean((x >= t[0]) & (x < t[1])), 100 * np.mean(x < t[0]), 100 * np.mean(x >= t[1]), " ".join(f"{e:.0f}" for e in early)))
# 512 최댓값 2번 층
xs = []
for p in probs:
    v = np.load(f"{D}/phi_win512/{p}.npz")["max1"][2]; xs.append(v[127::128])
x = np.concatenate(xs); t = (0.2965, 0.4207)
print("512 최댓값 2번 층: R/E/T %.1f/%.1f/%.1f, 중앙값 %.3f" % (100 * np.mean((x >= t[0]) & (x < t[1])), 100 * np.mean(x < t[0]), 100 * np.mean(x >= t[1]), np.median(x)))
