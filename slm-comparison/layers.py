"""4단계: 층 표와 설정 제안. 8B 의 usable_layers.py·골 위치 흩어짐 순위와 같은 기준. 모델은 쓰지 않는다.
  python slm-comparison/layers.py                 표를 찍고 calib/proposal.json 에 제안을 쓴다
  python slm-comparison/layers.py --accept        제안을 그대로 config.json 으로 (사람이 표를 보고 확정한 뒤에만)

층마다·(창, 기준)마다: 3봉이 나온 문제 수가 가장 많은 폭(여럿이면 가운데), 그 폭에서 3봉 문제들의 골 평균 = 문턱,
골 위치 흩어짐(문제 사이 최대 - 최소), R/E/T 비율(128스텝마다 한 스텝으로 판정), 쓸만함 = R·E·T 모두 10% 이상.
제안 (8B 에서 사람이 고른 방식을 규칙으로 옮긴 것. 확정은 사람이 한다):
  thinkv : 논문처럼 측정 층 4개(L*)의 희소도 평균 하나로 판정. 256칸 최댓값 기준에서 3봉 문제가 많은 층 4개, 평균 희소도로 다시 KDE 를 훑어 문턱
  tack   : (TACK, 예전 이름 이웃 조각) 8층 투표와 같은 꼴. 쓸만한 층에서 층마다 가장 나은 (창, 기준) 하나씩, 3봉 문제 수 내림 → 흩어짐 오름으로 8개. 주 층은 그중 256칸 첫째
"""
import json
import sys

import common  # noqa: F401
import numpy as np
import pandas as pd

from common import CONFIG, MODEL, PHI_DIR, PROPOSAL, SWEEP_CSV
from sweep import BWS, count


def lab(v, th):
    return np.where(np.isnan(v), "R", np.where(v < th[0], "E", np.where(v < th[1], "R", "T")))


def ret(xs, th):
    o = np.concatenate([lab(x[127::128], th) for x in xs])
    return [100 * float(np.mean(o == c)) for c in "RET"]


def best(rows_n3, d):
    """3봉 문제 수가 가장 많은 폭(가운데)과 그 폭의 골 평균·흩어짐."""
    n = int(rows_n3.n.max())
    bws = sorted(rows_n3[rows_n3.n == n].bw)
    bw = bws[len(bws) // 2]
    V = np.array([[float(x) for x in v.split()] for v in d[(d.bw == bw) & (d.n_peaks == 3)].valleys])
    return n, bw, V.mean(0), np.ptp(V, 0)


def table():
    d = pd.read_csv(SWEEP_CSV, dtype={"problem": str, "valleys": str}).fillna("")
    probs = sorted(d.problem.unique())
    Z = {p: np.load(PHI_DIR / f"{p}.npz") for p in probs}
    c = d[d.n_peaks == 3].groupby(["key", "layer", "bw"]).size().rename("n").reset_index()
    rows = []
    for (k, L), g in c.groupby(["key", "layer"]):
        n, bw, th, sp = best(g, d[(d.key == k) & (d.layer == L)])
        r = ret([Z[p][k][L] for p in probs], th)
        rows.append(dict(key=k, win=int(k[1:4]), ref=k.split("_")[1], layer=int(L), n=n, bw=bw, th=[round(float(x), 4) for x in th],
                         spread=round(float(sp.max()), 3), RET=[round(x) for x in r], usable=min(r) >= 10))
    return pd.DataFrame(rows), probs, Z


def mean_thinkv(layers, probs, Z, key="w256_max1"):
    """ThinKV: 층 여럿의 평균 희소도로 다시 KDE 를 훑어 문턱."""
    xs = [np.nanmean(np.stack([Z[p][key][L] for L in layers]), 0) for p in probs]
    found = []
    for bw in BWS:
        res = [count(x, bw) for x in xs]
        found.append((sum(n == 3 for n, _ in res), bw, [v for n, v in res if n == 3]))
    nmax = max(f[0] for f in found)
    if nmax == 0:
        return None
    cand = [f for f in found if f[0] == nmax]
    _, bw, V = cand[len(cand) // 2]
    th = np.array(V).mean(0)
    return dict(layers=[int(x) for x in layers], key=key, n=nmax, bw=bw, theta=[round(float(x), 4) for x in th], RET=[round(x) for x in ret(xs, th)])


def main():
    t, probs, Z = table()
    P = len(probs)
    pd.set_option("display.width", 200)
    print(f"문제 {P}개. 3봉 문제 수가 많은 순 (상위 40줄)")
    print(t.sort_values(["n", "spread"], ascending=[False, True]).head(40).to_string(index=False))
    top4 = t[t.key == "w256_max1"].sort_values(["n", "spread"], ascending=[False, True]).layer.head(4).tolist()
    tk = mean_thinkv(sorted(top4), probs, Z)
    u = t[t.usable].sort_values(["n", "spread"], ascending=[False, True]).drop_duplicates("layer")
    pick = u.head(8)
    main_row = next((r for _, r in pick.iterrows() if r.win == 256), None)
    if main_row is None:                                 # 주 층은 256칸이어야 한다 (8B 엔진의 약속)
        main_row = u[u.win == 256].iloc[0]
        pick = pd.concat([main_row.to_frame().T, pick[pick.layer != main_row.layer].head(7)])
    ch = dict(main=[int(main_row.layer), main_row.ref, main_row.th],
              extras=[[int(r.layer), r.ref, r.th, int(r.win)] for _, r in pick.iterrows() if int(r.layer) != int(main_row.layer)],
              note=pick[["layer", "win", "ref", "n", "spread", "RET"]].to_dict("records"))
    prop = {"model": MODEL, "problems": probs, "thinkv": tk, "tack": ch}
    PROPOSAL.write_text(json.dumps(prop, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("\n제안 ThinKV (층 4개 평균):", json.dumps(tk, ensure_ascii=False))
    print("제안 TACK (8층):", json.dumps({k: v for k, v in ch.items() if k != "note"}, ensure_ascii=False, default=str))
    print(f"→ {PROPOSAL}. 사람이 확인한 뒤 --accept 로 config.json 을 만든다")


if __name__ == "__main__":
    if "--accept" in sys.argv:
        CONFIG.write_text(PROPOSAL.read_text())
        print("config.json 을 썼다:", CONFIG)
    else:
        main()
