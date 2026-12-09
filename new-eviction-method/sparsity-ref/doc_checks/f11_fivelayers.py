"""지적 11 확인: 256칸 5개 층 조합(02:02). 층마다 폭을 '가장 넓은 폭'으로 잡을 때와 '가운데 폭'으로 잡을 때."""
import sys
import numpy as np
import pandas as pd
import os as _os
H = sys.argv[1] if len(sys.argv) > 1 else _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")
d = pd.read_csv(f'{H}/sweep_bw.csv', dtype={'problem': str, 'valleys': str}).fillna('')
probs = sorted(d.problem.unique())
Z = {p: np.load(f'{H}/phi/{p}.npz') for p in probs}


def lab(v, th):
    return np.where(np.isnan(v), 'R', np.where(v < th[0], 'E', np.where(v < th[1], 'R', 'T')))


def vote(A):
    out, tie = [], 0
    for col in A.T:
        c = {x: (col == x).sum() for x in 'RET'}
        m = max(c.values()); w = [x for x in 'RET' if c[x] == m]
        out.append(w[0] if len(w) == 1 else 'R'); tie += len(w) > 1
    return np.array(out), tie


for m in ('max1', 'top5'):
    g = d[(d.method == m) & (d.n_peaks == 3)]
    cnt = g.groupby(['layer', 'bw']).size().rename('n').reset_index()
    best = cnt.sort_values(['n', 'bw'], ascending=[False, False]).groupby('layer').head(1).sort_values('n', ascending=False).head(5)
    layers = [int(x) for x in best.layer]
    for rule in ('가장 넓은 폭', '가운데 폭'):
        cols = []
        desc = []
        for L in layers:
            c = cnt[cnt.layer == L]; n = c.n.max(); bws = sorted(c[c.n == n].bw)
            bw = bws[-1] if rule == '가장 넓은 폭' else bws[len(bws) // 2]
            s = g[(g.layer == L) & np.isclose(g.bw, bw)]
            V = np.array([[float(x) for x in v.split()] for v in s.valleys]); th = V.mean(0)
            desc.append(f'{L}번 폭 {bw:.2f} ({n}/9, {th[0]:.3f}/{th[1]:.3f}) [최다 폭 {bws[0]:.2f}~{bws[-1]:.2f}]')
            cols.append(np.concatenate([lab(Z[p][m][L][127::128], th) for p in probs]))
        A = np.array(cols)
        v, tie = vote(A)
        n = len(v)
        agree = np.mean([(col == col[0]).all() for col in A.T]); maj = np.mean([max((col == x).sum() for x in 'RET') >= 3 for col in A.T])
        print(f'== {m}, {rule}: ' + '; '.join(desc))
        print('   R/E/T %.1f / %.1f / %.1f | 정하지 못한 구간 %d (%.2f%%) | 구간 %d | 5층 모두 같음 %.1f%%, 3층 이상 %.1f%%' % (*[100 * np.mean(v == x) for x in 'RET'], tie, 100 * tie / n, n, 100 * agree, 100 * maj))
