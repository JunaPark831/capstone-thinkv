"""256칸·512칸 창, 최댓값·상위 5개 기준에서 3봉 문제 수가 많은 층을 모아 표로. 층마다 3봉이 가장 많은 폭(여럿이면 가운데).
쓸만함 = 128스텝마다 한 스텝 판정에서 R·E·T 가 모두 10% 이상.
  .venv-kvpress/bin/python new-eviction-method/sparsity-ref/usable_layers.py"""
import numpy as np
import pandas as pd

from collect_rows import HERE

SRC = {"256": ("sweep_bw.csv", "phi"), "512": ("sweep_win512.csv", "phi_win512")}
REF = {"max1": "최댓값", "top5": "상위5"}


def lab(v, th):
    return np.where(np.isnan(v), "R", np.where(v < th[0], "E", np.where(v < th[1], "R", "T")))


rows = []
for w, (csv, pdir) in SRC.items():
    d = pd.read_csv(HERE / csv, dtype={"problem": str, "valleys": str}).fillna("")
    probs = sorted(d.problem.unique())
    Z = {p: np.load(HERE / pdir / f"{p}.npz") for p in probs}
    c = d[d.n_peaks == 3].groupby(["method", "layer", "bw"]).size().rename("n").reset_index()
    for (m, L), g in c.groupby(["method", "layer"]):
        n = g.n.max()
        if n < 7:
            continue
        bws = sorted(g[g.n == n].bw)
        bw = bws[len(bws) // 2]
        s = d[(d.method == m) & (d.layer == L) & (d.bw == bw)]
        V = np.array([[float(x) for x in v.split()] for v in s[s.n_peaks == 3].valleys])
        th = V.mean(0)
        o = np.concatenate([lab(Z[p][m][L][127::128], th) for p in probs])
        ret = [100 * np.mean(o == x) for x in "RET"]
        early = []
        for p in probs:
            lo = np.where(Z[p][m][L] < th[0])[0]
            if len(lo):
                early.append(100 * np.mean(lo < 2000))
        rows.append(dict(창=w, 기준=REF[m], 층=int(L), 문제=f"{n}/9", n=n,
                         폭=f"{bws[0]:.2f}" if len(bws) == 1 else f"{bws[0]:.2f}~{bws[-1]:.2f}",
                         빠진=",".join(f"{r.problem}({r.n_peaks})" for _, r in s[s.n_peaks != 3].iterrows()),
                         문턱=f"{th[0]:.3f}/{th[1]:.3f}", 골1폭=round(np.ptp(V[:, 0]), 2), 골2폭=round(np.ptp(V[:, 1]), 2),
                         RET="/".join(f"{x:.0f}" for x in ret), E초반=round(np.mean(early)),
                         중앙=round(float(np.nanmedian(np.concatenate([Z[p][m][L] for p in probs]))), 2),
                         쓸만=min(ret) >= 10))
t = pd.DataFrame(rows).sort_values(["n", "창", "기준", "층"], ascending=[False, True, True, True])
for title, sel in (("8~9문제", t.n >= 8), ("7문제", t.n == 7)):
    print(f"\n== {title}")
    print(t[sel].drop(columns="n").to_string(index=False))
