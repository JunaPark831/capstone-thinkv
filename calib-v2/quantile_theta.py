"""임계값 다시 잡기: 측정 방식은 지금 캘리브레이션과 같고(레이어 24, win256_mid@max1, 128스텝 구간 평균),
θ만 봉우리 사이 골 대신 '9문제 구간 평균을 합친 분포의 33%·67% 지점'으로 바꾼다.

구간 평균은 실행 중 분류기(thinkv/press.py `_label`)와 같게 0번 스텝부터 128개씩 끊은 평균이다(이동평균 아님).
사용: .venv-kvpress/bin/python -I calib-v2/quantile_theta.py   → calib-v2/result/theta.json
"""
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "calib/sparsity/s1k_llama8b_p15_masked"      # 지금 캘리브레이션(#7)을 뽑은 그 데이터
OUT = ROOT / "calib-v2/result"
CHANNEL, LAYER, TAU = "win256_mid@max1", 24, 128
OLD = (0.29549902152641877, 0.4931506849315068)           # 지금 캘리브레이션 θ (calibration_chosen.json)


def blocks(x):
    """0번 스텝부터 TAU개씩 끊은 구간 평균. 꽉 찬 구간만(실행 중에도 마지막 덜 찬 구간은 라벨에 안 쓰인다)."""
    n = len(x) // TAU
    return np.nanmean(x[: n * TAU].reshape(n, TAU), axis=1)


def ert(b, th):
    c = np.digitize(b, th)                                   # 0=E, 1=R, 2=T (낮은 희소도부터)
    return [round(float((c == k).mean()), 3) for k in range(3)]


def main():
    per = {}
    for f in sorted(DATA.glob("*.pt")):
        r = torch.load(f, weights_only=True)
        per[f.stem] = blocks(r["sparsity"][r["variants"].index(CHANNEL), LAYER].float().numpy())
    pool = np.concatenate(list(per.values()))
    pool = pool[~np.isnan(pool)]
    th = [float(t) for t in np.quantile(pool, [1 / 3, 2 / 3])]

    res = {"name": "33/67% quantile on #7 measurement", "channel": CHANNEL, "layer": LAYER, "tau": TAU,
           "source": str(DATA.relative_to(ROOT)), "problems": list(per), "n_blocks": int(len(pool)),
           "theta": th, "theta_old": list(OLD),
           "frac_E_R_T_pooled": {"new": ert(pool, th), "old": ert(pool, OLD)},
           "frac_E_R_T_per_problem": {k: {"blocks": int(len(b)), "new": ert(b, th), "old": ert(b, OLD)}
                                      for k, b in per.items()}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "theta.json").write_text(json.dumps(res, indent=1))
    print(f"θ = ({th[0]:.4f}, {th[1]:.4f})   지금 θ = ({OLD[0]:.4f}, {OLD[1]:.4f})   구간 {len(pool)}개")
    print(f"합친 E/R/T  새 θ {res['frac_E_R_T_pooled']['new']}  지금 θ {res['frac_E_R_T_pooled']['old']}")
    for k, v in res["frac_E_R_T_per_problem"].items():
        print(f"  {k} 구간 {v['blocks']:3d}  새 {v['new']}  지금 {v['old']}")


if __name__ == "__main__":
    main()
