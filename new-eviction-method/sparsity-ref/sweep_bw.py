"""KDE 폭을 0.99 → 0.20 (0.01 간격)으로 줄여 가며 두 기준(max1, top5) × 32개 층 × 문제마다 봉우리 수와 골을 센다.
규칙은 kde.py 와 같다 (calib/paper_calibration 의 kde_density·peaks_by_mass, 질량 2%·간격 0.05). 모델은 쓰지 않는다.
먼저 collect_phi_layers.py 로 phi/*.npz 를 만들어 둘 것.
  .venv-kvpress/bin/python new-eviction-method/sparsity-ref/sweep_bw.py
  .venv-kvpress/bin/python new-eviction-method/sparsity-ref/sweep_bw.py --dir phi_full --methods full_mid,full_nosink --top 1.0 --out sweep_full.csv
결과: sweep_bw.csv (기준, 폭, 층, 문제, 봉우리 수, 골들)
"""
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "calib/paper_calibration"))
from calibrate_paper import kde_density            # noqa: E402
from peaklike import peaks_by_mass, valleys_between    # noqa: E402

import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="phi")
ap.add_argument("--methods", default="max1,top5")
ap.add_argument("--top", type=float, default=0.99, help="가장 넓은 폭. 여기서 0.01씩 0.20 까지")
ap.add_argument("--out", default="sweep_bw.csv")
A = ap.parse_args()
BWS = [round(A.top - 0.01 * i, 2) for i in range(int(round((A.top - 0.20) / 0.01)) + 1)]   # 0.99 … 0.20


def job(arg):
    method, prob, layer = arg
    x = np.load(HERE / A.dir / f"{prob}.npz")[method][layer].astype(np.float64)
    x = x[np.isfinite(x)]
    res = []
    for bw in BWS:
        d = kde_density(x, bw)
        pk = peaks_by_mass(d, 0.02, 0.05) if d is not None else []
        res.append((method, bw, layer, prob, len(pk), " ".join(f"{v:.3f}" for v in valleys_between(d, pk)) if len(pk) else ""))
    return res


if __name__ == "__main__":
    probs = sorted(f.stem for f in (HERE / A.dir).glob("*.npz"))
    args = [(m, p, L) for m in A.methods.split(",") for p in probs for L in range(32)]
    with Pool() as pool, open(HERE / A.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "bw", "layer", "problem", "n_peaks", "valleys"])
        for i, rows in enumerate(pool.imap_unordered(job, args, chunksize=4)):
            w.writerows(rows)
            if i % 64 == 0:
                print(f"{i}/{len(args)}", flush=True)
    print("done", HERE / A.out, f"폭 {BWS[0]}…{BWS[-1]} ({len(BWS)}개), 문제 {len(probs)}개")
