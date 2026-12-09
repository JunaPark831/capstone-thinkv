"""3단계: KDE 폭을 0.99 → 0.20 (0.01 간격)으로 줄여 가며, (창 × 기준) × 층 × 문제마다 봉우리 수와 골을 센다. 모델은 쓰지 않는다.
규칙은 8B 와 같다 (calib/paper_calibration 의 kde_density·peaks_by_mass: 구역 질량 2% 이상, 봉우리 간격 0.05 이상, 골 = 봉우리 사이 최솟값).
ThinKV 용으로, 이름이 mean_ 으로 시작하는 키(층 여럿의 평균 희소도)도 --mean 으로 같이 셀 수 있다 (layers.py 가 부른다).
  python slm-comparison/sweep.py              빠진 문제를 세고 calib/sweep.csv 로 합친다
  python slm-comparison/sweep.py --prob 0003  한 문제만 (follow.sh 가 생성이 끝난 문제부터 바로 부른다) → calib/sweep/0003.csv
코어 수: SWEEP_PROCS (기본 8. 모델이 도는 중이면 남는 코어만).
결과: calib/sweep.csv (key, bw, layer, problem, n_peaks, valleys)
"""
import csv
import os
import sys
import time
from multiprocessing import Pool

import common  # noqa: F401
import numpy as np

from common import CALIB, PHI_DIR, ROOT, SWEEP_CSV

PART = CALIB / "sweep"          # 문제마다 한 파일 (2026-12-08 사용자: "문제 다 풀고 3봉찾는작업 시작하지 말고" → 생성과 나란히)
HEAD = ["key", "bw", "layer", "problem", "n_peaks", "valleys"]

sys.path.insert(0, str(ROOT / "calib/paper_calibration"))
from calibrate_paper import kde_density            # noqa: E402
from peaklike import peaks_by_mass, valleys_between    # noqa: E402

BWS = [round(0.99 - 0.01 * i, 2) for i in range(80)]   # 0.99 … 0.20


def count(x, bw):
    """값 x 의 KDE(폭 bw)에서 (봉우리 수, 골들)."""
    x = x[np.isfinite(x)].astype(np.float64)
    d = kde_density(x, bw)
    pk = peaks_by_mass(d, 0.02, 0.05) if d is not None else []
    return len(pk), (valleys_between(d, pk) if len(pk) else [])


def job(arg):
    key, prob, layer = arg
    x = np.load(PHI_DIR / f"{prob}.npz")[key][layer]
    out = []
    for bw in BWS:
        n, v = count(x, bw)
        out.append((key, bw, layer, prob, n, " ".join(f"{t:.4f}" for t in v)))
    return out


def one(prob):
    """한 문제의 모든 (키, 층) × 폭. 다 쓴 뒤에 이름을 바꿔, 반쯤 쓴 파일을 끝난 것으로 읽지 않게 한다."""
    PART.mkdir(parents=True, exist_ok=True)
    dst, tmp = PART / f"{prob}.csv", PART / f"{prob}.csv.part"
    if dst.exists():
        return
    tmp.touch()
    z = np.load(PHI_DIR / f"{prob}.npz")
    keys, nL = list(z.keys()), z[list(z.keys())[0]].shape[0]
    args = [(k, prob, L) for k in keys for L in range(nL)]
    t0 = time.time()
    with Pool(int(os.environ.get("SWEEP_PROCS", 8))) as pool, open(tmp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(HEAD)
        for rows in pool.imap_unordered(job, args, chunksize=2):
            w.writerows(rows)
    tmp.rename(dst)
    print(f"[{prob}] 봉우리 세기 끝: 키 {len(keys)} × 층 {nL} × 폭 {len(BWS)}, {(time.time() - t0) / 60:.1f}분", flush=True)


def main():
    probs = sorted(f.stem for f in PHI_DIR.glob("*.npz"))
    for p in probs:
        while (PART / f"{p}.csv.part").exists() and not (PART / f"{p}.csv").exists():   # 다른 프로세스가 세는 중
            time.sleep(20)
        one(p)
    with open(SWEEP_CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(HEAD)
        for p in probs:
            w.writerows(list(csv.reader(open(PART / f"{p}.csv")))[1:])
    print("done", SWEEP_CSV, f"문제 {len(probs)}개, 폭 {BWS[0]}…{BWS[-1]}")


if __name__ == "__main__":
    one(sys.argv[sys.argv.index("--prob") + 1]) if "--prob" in sys.argv else main()
