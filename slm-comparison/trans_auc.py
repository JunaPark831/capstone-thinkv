"""층 희소도가 "다음 토큰이 전환 낱말(Wait·But·…)"인지를 가르는 정도(AUC)를 층마다 잰다. 모델은 올리지 않는다(토크나이저만).
사용 (저장소 맨 위에서): python slm-comparison/trans_auc.py qwen3-1.7b Qwen3-1.7B   →  calib/<모델>/trans_auc.json  (값 둘: 전체, 문장 끝·줄바꿈 다음 스텝만)"""
import glob, sys, json, numpy as np, torch
from transformers import AutoTokenizer
tag, mdir = sys.argv[1], sys.argv[2]
C=f"slm-comparison/calib/{tag}"; tok=AutoTokenizer.from_pretrained(f"slm-comparison/models/{mdir}")
W={"Wait","But","Alternatively","Hmm","However","Actually"}
def auc(pos,neg):
    x=np.concatenate([pos,neg]); r=x.argsort().argsort()+1
    return (r[:len(pos)].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg))
D=[]
for f in sorted(glob.glob(f"{C}/phi/*.npz")):
    p=f.split("/")[-1][:-4]; ids=torch.load(f"{C}/gen/{p}.pt",weights_only=False)["token_ids"].tolist()
    s=[tok.decode([t]) for t in ids]
    nxt=np.array([x.strip() in W for x in s[1:]]); brk=np.array([("\n" in x) or x.strip().endswith((".","?")) for x in s[:-1]])
    D.append((np.load(f),nxt,brk))
out={}
for k in D[0][0].keys():
    for L in range(D[0][0][k].shape[0]):
        a=[[],[],[],[]]
        for z,n,b in D:
            x=z[k][L][:len(n)]; ok=np.isfinite(x)
            a[0].append(x[ok&n]); a[1].append(x[ok&~n]); a[2].append(x[ok&n&b]); a[3].append(x[ok&~n&b])
        c=[np.concatenate(v) for v in a]
        out[f"{k}:{L}"]=(round(auc(c[0],c[1]),3), round(auc(c[2],c[3]),3))
json.dump(out,open(f"{C}/trans_auc.json","w"))
nm=sum(n.sum() for _,n,_ in D); print(tag, f"전환 낱말 {nm:,}개 / 토큰 {sum(len(n) for _,n,_ in D):,}")
for k in ("w256_max1","w256_top5"):
    print(" ",k,"위치 뺀 AUC:"," ".join(f"{L}:{out[f'{k}:{L}'][1]:.2f}" for L in range(D[0][0][k].shape[0])))
