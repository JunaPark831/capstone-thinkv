"""지적 4 확인: 전체 문맥(full_mid) 31번 층, 첫 문턱 미만 스텝 중 첫 2000스텝 안의 비율 (usable_layers.py 와 같은 식)."""
import glob, os, sys
import numpy as np
import pandas as pd
import os as _os
H = sys.argv[1] if len(sys.argv) > 1 else _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")
d = pd.read_csv(os.path.join(H, "sweep_full.csv"), dtype={"problem": str, "valleys": str}).fillna("")
print("sweep_full 열:", list(d.columns), "폭 수", d.bw.nunique(), "폭 범위", d.bw.min(), d.bw.max(), "행", len(d))
s = d[(d.method == "full_mid") & (d.layer == 31) & np.isclose(d.bw, 0.62)]
print(s[["problem", "n_peaks", "valleys"]].to_string(index=False))
V = np.array([[float(x) for x in v.split()] for v in s[s.n_peaks == 3].valleys])
th = V.mean(0)
print("3봉 문제 수", len(V), "문턱", th.round(4))
early1, early2 = [], []
for f in sorted(glob.glob(os.path.join(H, "phi_full", "*.npz"))):
    z = np.load(f)["full_mid"][31]
    lo1 = np.where(z < th[0])[0]; lo2 = np.where(z < th[1])[0]
    e1 = 100 * np.mean(lo1 < 2000); e2 = 100 * np.mean(lo2 < 2000)
    early1.append(e1); early2.append(e2)
    print(os.path.basename(f), "스텝", len(z), "첫 문턱 미만 %d개 중 2000 안 %.1f%% | 둘째 문턱 미만 %d개 중 %.1f%%" % (len(lo1), e1, len(lo2), e2))
print("첫 문턱: 평균 %.2f, 범위 %.1f ~ %.1f" % (np.mean(early1), min(early1), max(early1)))
print("둘째 문턱: 평균 %.2f, 범위 %.1f ~ %.1f" % (np.mean(early2), min(early2), max(early2)))
