"""measure_layers.py 결과: 층별 희소도 분포와, 8B 경계값(0.2955, 0.4932)으로 128스텝 구간에 라벨을 붙였을 때의 비율."""
import sys, torch, collections
d = torch.load(sys.argv[1])
phi, std, top = d["phi"], d["std"], d["top"]          # (층, 스텝)
TH = (0.2955, 0.4932)
tau = 128
T = phi.shape[1]
nb = T // tau                                         # 꽉 찬 구간만
print("model", d["repo"].split("/")[-1], "case", d["case"], "P", d["P"], "gen_len", d["gen_len"], "steps", T, "꽉 찬 구간", nb)
print("층  스텝별 phi p10/p50/p90   구간평균 phi min/p50/max   8B 경계값 라벨 E/R/T(구간 수)   창 안 로짓 표준편차  최댓값-평균")
for i, l in enumerate(d["layers"]):
    x = phi[i]
    q = torch.quantile(x[~x.isnan()], torch.tensor([0.1, 0.5, 0.9]))
    b = torch.stack([x[k * tau:(k + 1) * tau].nanmean() for k in range(nb)])
    lab = ["E" if v < TH[0] else "R" if v < TH[1] else "T" for v in b.tolist()]
    c = collections.Counter(lab)
    mark = "  <== 측정 층(기본값 24)" if l == 24 else ""
    print(f"{l:2d}   {q[0]:.3f}/{q[1]:.3f}/{q[2]:.3f}        {b.min():.3f}/{b.median():.3f}/{b.max():.3f}          {c['E']:2d}/{c['R']:2d}/{c['T']:2d}  {''.join(lab) if l == 24 else ''}"
          f"      {std[i].mean():.2f}   {top[i].mean():.2f}{mark}")
i24 = d["layers"].index(24)
b = [round(phi[i24][k * tau:(k + 1) * tau].nanmean().item(), 4) for k in range(nb)]
print("층 24 구간평균 phi:", b)
text = d["text"]
import re
m = re.search(r"(\b\w+\b)(?:\s+\1){20,}", text)
print("같은 낱말 20번 넘게 반복:", (m.start(), m.group()[:60]) if m else None, "| </think> 있음:", "</think>" in text, "| 글자 수", len(text))
print("--- 끝부분:", text[-500:].replace("\n", " "))
