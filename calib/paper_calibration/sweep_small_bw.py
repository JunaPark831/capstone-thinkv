"""더 작은 KDE 폭에서 봉우리 수 (스텝별 희소도, 지금 쓰는 측정 정의 win256_mid@max1). 모델을 올리지 않는다."""
import json, sys, time
import numpy as np
from scipy.signal import find_peaks
sys.path.insert(0, "calib/paper_calibration")
from calibrate_paper import XS, kde_density, load_series

V, TH, TAU, LAYER = "win256_mid@max1", (0.2955, 0.4932), 128, 24
series, meta = load_series("calib/sparsity/s1k_llama8b_p15_masked", V)
names = [m["file"][:4] for m in meta]
P, L = len(series), series[0].shape[0]
out = {}
x24 = [s[LAYER][np.isfinite(s[LAYER])].astype(np.float64) for s in series]
u = np.unique(np.concatenate(x24))
print(f"문제 {P}개, 레이어 {L}, 스텝 수 {[s.shape[1] for s in series]}")
print(f"레이어 {LAYER}: 서로 다른 값 {len(u)}개, 값 사이 간격 중앙값 {np.median(np.diff(u)):.4f}, 표준편차 {np.mean([x.std() for x in x24]):.3f}")
for bw in (1.0, 0.5, 0.3, 0.2, 0.1):
    t0 = time.time()
    n0 = np.zeros((P, L), int); n5 = np.zeros((P, L), int)
    for p, arr in enumerate(series):
        for l in range(L):
            x = arr[l][np.isfinite(arr[l])].astype(np.float64)
            d = kde_density(x, bw)
            if d is None: continue
            n0[p, l] = len(find_peaks(d)[0])                              # 필터 없음 (논문 문자 그대로)
            n5[p, l] = len(find_peaks(d / d.max(), prominence=0.05)[0])   # 꼭대기의 5%보다 얕은 요철은 버림
    h = np.mean([len(x) ** -0.2 * x.std(ddof=1) * bw for x in x24])
    row = dict(h24=round(float(h), 4))
    for tag, n in (("필터없음", n0), ("요철제거", n5)):
        ex3 = (n == 3).sum(0)
        row[tag] = dict(Lstar=[int(l) for l in range(L) if ex3[l] == P], 최대=f"{int(ex3.max())}/{P} (레이어 {int(ex3.argmax())})",
                        중앙값=float(np.median(n)), 레이어24=n[:, LAYER].tolist())
    d = kde_density(np.concatenate(x24), bw)
    pk = find_peaks(d / d.max(), prominence=0.05)[0]
    row["합친분포_레이어24_봉우리"] = [round(float(XS[i]), 3) for i in pk]
    out[bw] = row
    print(f"\n폭 ×{bw} (레이어 {LAYER}에서 h≈{h:.4f}, {time.time()-t0:.0f}s)")
    for tag in ("필터없음", "요철제거"):
        r = row[tag]
        print(f"  {tag}: 9문제 모두 3봉인 레이어 {r['Lstar'] or '없음'} | 3봉인 문제 수 최대 {r['최대']} | 봉우리 수 중앙값 {r['중앙값']:.0f} | 레이어 24 문제별 {r['레이어24']}")
    print(f"  9문제 합친 분포(레이어 24, 요철 제거) 봉우리 위치: {row['합친분포_레이어24_봉우리']}")
json.dump(out, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)

print("\n== 지금 경계값으로 분류하면 (레이어 24)")
for tag, pick in (("128스텝 평균", lambda x, n: np.nanmean(x[:n * TAU].reshape(n, TAU), 1)), ("갱신 시점 한 스텝", lambda x, n: x[TAU - 1:n * TAU:TAU])):
    lab = []
    sw = []
    for s in series:
        x = s[LAYER].astype(np.float64); n = len(x) // TAU
        c = np.digitize(pick(x, n), TH)
        lab.append(c); sw.append((c[1:] != c[:-1]).mean())
    c = np.concatenate(lab)
    print(f"  {tag}: 실행 {np.mean(c==0):.0%} / 추론 {np.mean(c==1):.0%} / 전환 {np.mean(c==2):.0%} | 이웃 구간에서 라벨이 바뀌는 비율 {min(sw):.0%}~{max(sw):.0%} (문제별)")

print("\n== 9문제 합친 분포에서 봉우리가 3개 나오는 폭의 골(경계값 후보)과 그 경계값으로 한 스텝 분류한 비율")
allx = np.concatenate(x24)
for bw in (0.25, 0.2, 0.15):
    d = kde_density(allx, bw)
    pk = find_peaks(d / d.max(), prominence=0.05)[0]
    va = [float(XS[a + int(np.argmin(d[a:b + 1]))]) for a, b in zip(pk[:-1], pk[1:])]
    depth = [round(float(1 - d[np.searchsorted(XS, v)] / min(d[a], d[b])), 3) for v, a, b in zip(va, pk[:-1], pk[1:])]
    msg = f"  폭 ×{bw}: 봉우리 {[round(float(XS[i]), 3) for i in pk]} 골 {[round(v, 3) for v in va]} 골 깊이(낮은 봉우리 대비) {depth}"
    if len(pk) == 3:
        c = np.concatenate([np.digitize(s[LAYER].astype(np.float64)[TAU - 1:(s.shape[1] // TAU) * TAU:TAU], va) for s in series])
        msg += f" | 실행 {np.mean(c==0):.0%} / 추론 {np.mean(c==1):.0%} / 전환 {np.mean(c==2):.0%}"
    print(msg)
