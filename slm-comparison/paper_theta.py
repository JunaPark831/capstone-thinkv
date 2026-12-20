"""논문 방식 문턱: 고른 층들의 층별·문제별 골 위치를 평균한다 (config 의 thinkv.theta 를 만든 계산). 모델 없음.
사용 (저장소 맨 위에서): SLM_MODEL=Qwen/Qwen3-1.7B python slm-comparison/paper_theta.py 9,14,22,27"""
import sys,os; sys.path.insert(0,'slm-comparison'); import layers, numpy as np, pandas as pd
from common import SWEEP_CSV
t,probs,Z=layers.table(); d=pd.read_csv(SWEEP_CSV,dtype={"problem":str,"valleys":str})
Ls=[int(x) for x in sys.argv[1].split(',')]; V=[]
for L in Ls:
    r=t[(t.key=='w256_max1')&(t.layer==L)].iloc[0]
    V+=[[float(x) for x in v.split()] for v in d[(d.key=='w256_max1')&(d.layer==L)&(d.bw==r.bw)&(d.n_peaks==3)].valleys]
th=np.array(V).mean(0); xs=[np.nanmean(np.stack([Z[p]['w256_max1'][L] for L in Ls]),0) for p in probs]
print(os.environ['SLM_MODEL'],Ls,"논문식 θ (층·문제별 골 평균,",len(V),"쌍)",th.round(4),"→ 평균 희소도 판정 R/E/T",[round(x) for x in layers.ret(xs,th)])
