"""라벨이 한쪽으로 쏠리면 ThinKVPress.plan_step 이 어떻게 달라지는지: 실제 클래스를 모델 없이 돌린다."""
import sys, statistics as st
sys.path[:0] = ["~/dev/thinkv-kvpress", "~/dev/thinkv-kvpress/thinkv/eval"]
from thinkv.press import ThinKVPress
from run_e4 import log_summary

def run(name, labfn, P=9122, think=1024, T=8000):
    pr = ThinKVPress(seed=0, quant="tbq", labels="periodic", budget=P + think, layer=-1)
    pr.prompt_len = P
    def _label(m, pr=pr):
        lab = labfn(m)
        pr.log["labels"].append(lab); pr.log["phi_block"].append(float("nan"))
        return lab
    pr._label = _label
    total = P
    nev = 0
    for t in range(1, T + 1):
        acts = pr.plan_step(t, total + 1)
        total = pr.log["cache_len"][-1]
        nev += sum(a[0] == "evict" for a in acts)
        assert sum(s["len"] for s in pr.segments) == total - P
    cl = pr.log["cache_len"]
    thought = [c - P for c in cl]
    pr.last_log = pr.log
    s = log_summary(pr)
    print(f"{name:10s} T={T} labels={''.join(pr.log['labels'])[:24]}.. 남는 생각 토큰 평균={st.mean(thought):7.1f} 최대={max(thought):5d} 끝={thought[-1]:5d} "
          f"avg_bits={s['avg_bits']:.3f} evict 동작 수={nev}")

for T in (3000, 8000):
    run("all-T", lambda m: "R" if m == 1 else "T", T=T)
    run("periodic", lambda m: "RRRRRRREET"[(m - 1) % 10], T=T)
    run("all-R", lambda m: "R", T=T)
    run("all-E", lambda m: "R" if m == 1 else "E", T=T)
    run("TT..R mix", lambda m: "R" if m == 1 else ("T" if m % 2 else "R"), T=T)
    print()
