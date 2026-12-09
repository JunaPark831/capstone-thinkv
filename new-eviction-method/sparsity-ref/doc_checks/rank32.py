import os
import numpy as np, pandas as pd
H=os.path.dirname(os.path.abspath(__file__))+'/../'
rows=[]
for win,f in ((256,'sweep_bw.csv'),(512,'sweep_win512.csv')):
    d=pd.read_csv(H+f,dtype={'problem':str,'valleys':str}).fillna('')
    d3=d[d.n_peaks==3]
    for (m,L),g in d3.groupby(['method','layer']):
        c=g.groupby('bw').size()
        mx=c.max()
        if mx<6: continue
        bws=sorted(c[c==mx].index)
        bw=bws[len(bws)//2]
        bw2=bws[len(bws)//2]
        s=g[np.isclose(g.bw,bw)]
        V=np.array([[float(x) for x in v.split()] for v in s.valleys])
        sp=np.ptp(V,0)
        rows.append((win,m,L,mx,bw,bw2,sp[0],sp[1],max(sp),V.mean(0)))
print(len(rows))
rows.sort(key=lambda r:r[8])
from collections import defaultdict
grp=defaultdict(list)
for i,r in enumerate(rows,1):
    print(i, r[0], r[1], r[2], f"{r[3]}/9 bw {r[4]:.2f} (alt {r[5]:.2f}) spread {r[6]:.3f}/{r[7]:.3f} key {r[8]:.4f} round {round(r[8]+1e-9,2):.2f} th {r[9].round(4)}")
    grp[f"{r[8]:.2f}"].append(i)
print({k:v for k,v in grp.items() if len(v)>1})

# 4.5절 표: (기준, 층) 짝마다 '3봉 문제 수의 최댓값'이 몇인 짝이 몇 개인가 (창별)
from collections import Counter
c=Counter((r[0],r[3]) for r in rows)
for win in (256,512): print(win,'칸:',{k:c[(win,k)] for k in (9,8,7,6)})
