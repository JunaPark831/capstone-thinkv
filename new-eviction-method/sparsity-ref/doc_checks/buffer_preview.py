"""스텝마다 라벨 + 유형별 버퍼(128개 차면 구간으로 닫음) 미리 보기. s1K 9문제의 스텝별 희소도(phi/, phi_win512/)로, 모델 없음. 문서 7.8절. 여기서는 모든 층이 같은 라벨을 쓴다고 보고 센다."""
import sys
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(D.parents[1]), str(D.parents[1] / "thinkv/eval")]
TAU, R8, BUDGET, PROMPT = 128, (91, 64, 45, 32, 23, 16, 11, 8), 3000, 100
V8 = [(18, "top5", (0.2983, 0.4323), 256), (13, "top5", (0.3563, 0.4874), 256), (30, "max1", (0.2549, 0.4685), 256), (14, "top5", (0.3767, 0.4936), 256),
      (9, "max1", (0.2981, 0.4577), 256), (3, "top5", (0.3394, 0.4790), 512), (19, "top5", (0.3631, 0.5506), 512), (24, "max1", (0.4883, 0.6740), 512)]
SETS = {"thinkv_24": [(24, "max1", (0.2955, 0.4932), 256)], "thinkv_new_7": [(7, "top5", (0.339, 0.443), 256)],
        "max_30_top5_7": [(7, "top5", (0.339, 0.443), 256), (30, "max1", (0.2549, 0.4685), 256)], "vote8": V8}
def combine(labs):
    n = {x: labs.count(x) for x in "RET"}; top = [x for x in "RET" if n[x] == max(n.values())]
    return top[0] if len(top) == 1 else "E" if top == ["E", "T"] else "R"
def cls(v, th):
    return "R" if v != v else "E" if v < th[0] else "R" if v < th[1] else "T"
def bump(s):
    if s["level"] >= len(R8): return 0
    s["level"] += 1; new = min(s["len"], R8[s["level"] - 1]); d = s["len"] - new; s["len"] = new; return d
def sim_buffer(labels):                    # 스텝마다 라벨, 유형별 버퍼. 닫힌 T 구간마다 그 전에 닫힌 구간을 한 단계씩, 예산은 T→E→R 오래된 순
    closed, opened, cl, tclose = [], {"R": 0, "E": 0, "T": 0}, [], 0
    for x in labels:
        opened[x] += 1
        if opened[x] == TAU:
            if x == "T":
                tclose += 1
                for s in closed: bump(s)
            closed.append({"type": x, "level": 0, "len": TAU}); opened[x] = 0
        total = PROMPT + sum(s["len"] for s in closed) + sum(opened.values())
        while total > BUDGET:
            cand = [s for s in closed if s["level"] < len(R8)]
            if not cand: break
            typ = next(t for t in "TER" if any(s["type"] == t for s in cand))
            total -= bump(next(s for s in cand if s["type"] == typ))
        cl.append(total)
    return np.mean(cl), cl[-1], tclose, len(closed)
def sim_now(steplabels):                   # 지금 방식: 구간 m 의 라벨 = 앞 구간 마지막 스텝의 라벨, 첫 구간 R
    import thinkv.press as tp
    p = tp.ThinKVPress(budget=BUDGET, retain=R8); p.prompt_len = PROMPT
    segl = ["R"] + [steplabels[m * TAU - 1] for m in range(1, (len(steplabels) - 1) // TAU + 1)]
    it = iter(segl); p._label = lambda m: next(it)
    total = PROMPT
    for t in range(1, len(steplabels) + 1):
        p.plan_step(t, total + 1); total = p.log["cache_len"][-1]
    cl = p.log["cache_len"]
    return np.mean(cl), cl[-1], segl.count("T"), len(segl)
probs = sorted(f.stem for f in (D / "phi").glob("*.npz"))
data = {p: {256: np.load(D / "phi" / f"{p}.npz"), 512: np.load(D / "phi_win512" / f"{p}.npz")} for p in probs}
print("문제 길이:", {p: data[p][256]["max1"].shape[1] for p in probs}, "| 키", list(data[probs[0]][256].keys()), list(data[probs[0]][512].keys()))
for name, layers in SETS.items():
    allv, flips, n, res_b, res_n = "", 0, 0, [], []
    for p in probs:
        per = [[cls(v, th) for v in data[p][win][ref][L]] for L, ref, th, win in layers]
        lab = [combine(list(x)) if len(layers) > 1 else x[0] for x in zip(*per)]
        allv += "".join(lab); flips += sum(a != b for a, b in zip(lab, lab[1:])); n += len(lab) - 1
        res_b.append(sim_buffer(lab)); res_n.append(sim_now(lab))
    sh = [100 * allv.count(x) / len(allv) for x in "RET"]
    b, w = np.array(res_b), np.array(res_n)
    print(f"\n{name}: 스텝마다 R/E/T {sh[0]:.1f}/{sh[1]:.1f}/{sh[2]:.1f} | 이웃 스텝과 라벨이 다른 비율 {100*flips/n:.1f}% (같은 라벨이 이어지는 평균 길이 {n/max(flips,1):.1f}스텝)")
    print(f"  지금(128스텝마다 한 번): 평균 캐시 {w[:,0].mean():.0f}, 끝 캐시 {w[:,1].mean():.0f}, T 구간 {int(w[:,2].sum())}/{int(w[:,3].sum())}")
    print(f"  버퍼 방식            : 평균 캐시 {b[:,0].mean():.0f}, 끝 캐시 {b[:,1].mean():.0f}, 닫힌 T 구간 {int(b[:,2].sum())}/{int(b[:,3].sum())}")
