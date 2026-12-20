"""저장된 라벨만으로 퇴출 계획을 다시 따라가(모델 없음) 퇴출이 왜 일어났는지 센다.
  T 규칙 = 전환(T) 구간이 닫힐 때 앞 구간을 한 단계씩 줄임 (예산과 무관). 예산 규칙 = 캐시가 예산을 넘으면 줄임.
ThinKV: 128토큰 구간마다 라벨 (doc_checks/replay_doc.py 의 replay 와 같은 순서). TACK: 대(층 묶음)마다 스텝 라벨, run_calib.BufferPress.plan_band 를 그대로 부른다."""
import sys, json, types, statistics as st
import os
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [R, R + "/new-eviction-method/sparsity-ref", R + "/slm-comparison"]
BUDGET, TAU = 3000, 128

def thinkv(labels, prompt, gen, retain=(64, 32, 16, 8, 4)):
    segs, cl = [], []
    o = dict(t_events=0, t_drop=0, b_steps=0, b_drop=0, first_b=None)
    def bump(s):
        if s["level"] >= len(retain): return 0
        s["level"] += 1; new = min(s["len"], retain[s["level"] - 1]); d = s["len"] - new; s["len"] = new; return d
    for t in range(1, gen):
        m = (t - 1) // TAU + 1
        if (t - 1) % TAU == 0:
            if m > 1:
                segs[-1]["closed"] = True
                if segs[-1]["type"] == "T":
                    o["t_events"] += 1
                    for s in segs[:-1]: o["t_drop"] += bump(s)
            segs.append({"type": labels[m - 1], "level": 0, "len": 0, "closed": False})
        segs[-1]["len"] += 1
        total = prompt + sum(s["len"] for s in segs); hit = False
        while total > BUDGET:
            cand = [i for i, s in enumerate(segs) if s["closed"] and s["level"] < len(retain)]
            if not cand: break
            typ = next(x for x in "TER" if any(segs[i]["type"] == x for i in cand))
            d = bump(segs[min(i for i in cand if segs[i]["type"] == typ)]); total -= d; o["b_drop"] += d; hit = True
        if hit:
            o["b_steps"] += 1; o["first_b"] = o["first_b"] or t
        cl.append(total)
    o.update(end=cl[-1], mean=sum(cl) / len(cl), mx=max(cl), nev=sum(b < a + 1 for a, b in zip(cl, cl[1:])), steps=len(cl))
    return o

def tack_band(labels, prompt, BP, retain=(91, 64, 45, 32, 23, 16, 11, 8, 7, 6, 5, 4, 3, 2, 1, 0), tfloor=8):
    me = types.SimpleNamespace(retain=retain, tfloor=tfloor, tau=TAU, budget=BUDGET, quant=None, group=16)
    picks = [0]
    def pick(s, fl):
        i = BP.pick(me, s, fl); picks[0] += i is not None; return i
    me.pick = pick
    s = {"segs": [], "open": {}, "closed": [], "labels": [], "types": [], "cache_len": []}
    o = dict(t_events=0, t_drop=0, b_steps=0, b_drop=0, first_b=None)
    fl = retain.index(tfloor) + 1
    total = prompt
    for t, x in enumerate([None] + list(labels), 1):
        tdrop = 0
        if x == "T" and x in s["open"] and s["segs"][s["open"][x]]["len"] == TAU - 1:      # 이 스텝에 T 구간이 닫힌다
            tdrop = sum(max(0, s["segs"][j]["len"] - retain[s["segs"][j]["level"]]) for j in s["closed"] if s["segs"][j]["level"] < fl)
            o["t_events"] += 1; o["t_drop"] += tdrop
        picks[0] = 0
        BP.plan_band(me, s, x, total)
        new = s["cache_len"][-1]
        if picks[0]:
            o["b_steps"] += 1; o["b_drop"] += total - new - tdrop; o["first_b"] = o["first_b"] or t
        else:
            assert total - new == tdrop, (t, total, new, tdrop)
        total = new + 1
    cl = s["cache_len"]
    o.update(end=cl[-1], mean=sum(cl) / len(cl), mx=max(cl), nev=sum(b < a + 1 for a, b in zip(cl, cl[1:])), steps=len(cl))
    return o

def capped(m, r, budget, BP=None, cap=32768, tfloor=8):
    """한 실행을 상한(cap) 토큰 안에서만 따라간다. TACK 은 층 수로 가중 평균. 돌려주는 값: 예산 스텝·T 닫힘·줄인 토큰·평균/최대 캐시·예산에 닿았나."""
    global BUDGET
    BUDGET = budget; g = min(r["gen_len"], cap)
    if m == "thinkv":
        o = thinkv(r["labels"][:(g + TAU - 1) // TAU], r["input_len"], g)
        return dict(b=o["b_steps"], t=o["t_events"], td=o["t_drop"], bd=o["b_drop"], mean=o["mean"], mx=o["mx"], hit=bool(o["first_b"]))
    B = {k: tack_band(lab[:g], r["input_len"] + 1, BP, tfloor=tfloor) for k, lab in r["labels_step"].items()}
    w = r["band_layers"]; n = sum(w.values()); avg = lambda key: sum(B[k][key] * w[k] for k in B) / n
    return dict(b=avg("b_steps"), t=avg("t_events"), td=avg("t_drop"), bd=avg("b_drop"), mean=avg("mean"), mx=avg("mx"), hit=any(v["first_b"] for v in B.values()))

def table(BP):
    """python slm-comparison/evict_replay.py --table : 상한 32,768 토큰 안에서 퇴출이 어느 규칙에서 나왔는지 (README 의 표)."""
    md = lambda xs: st.median(xs) if xs else float("nan")
    print("| 실행 | 예산 | 끝난 실행 | 예산에 닿은 실행 | 예산 퇴출 스텝(중앙) | 닫힌 T 구간(중앙) | 줄인 토큰 중 T 규칙 몫(중앙) | 평균 캐시(중앙) | 최대 캐시(범위) |\n|" + "---|" * 9)
    rows = {}
    for root, budget in (("result", 3000), ("result_b16384", 16384)):
        for tag in ("qwen3-1.7b", "qwen3-4b"):
            for m in ("thinkv", "tack"):
                f = f"{R}/slm-comparison/{root}/{tag}/{m}.jsonl"
                if not os.path.exists(f): continue
                V = {}
                for l in open(f):
                    r = json.loads(l); V[r["id"]] = capped(m, r, budget, BP)
                rows[(root, tag, m)] = V; v = list(V.values())
                print(f"| {tag[6:].upper()} {'ThinKV' if m == 'thinkv' else 'TACK'} | {budget:,} | {len(v)} | {sum(x['hit'] for x in v)} | {md([x['b'] for x in v]):.0f} | {md([x['t'] for x in v]):.0f} | "
                      f"{100 * md([x['td'] / max(1, x['td'] + x['bd']) for x in v]):.0f}% | {md([x['mean'] for x in v]):,.0f} | {min(x['mx'] for x in v):,.0f} ~ {max(x['mx'] for x in v):,.0f} |")
    print("\n4B, 문제별 (예산 퇴출 스텝 / 닫힌 T 구간 / 최대 캐시)\n| 문제 | ThinKV 3,000 | ThinKV 16,384 | TACK 3,000 | TACK 16,384 |\n|" + "---|" * 5)
    for i in rows[("result", "qwen3-4b", "tack")]:
        c = [i[4:]]
        for m in ("thinkv", "tack"):
            for root in ("result", "result_b16384"):
                x = rows.get((root, "qwen3-4b", m), {}).get(i); c.append("·" if x is None else f"{x['b']:.0f} / {x['t']:.0f} / {x['mx']:,.0f}")
        print("| " + " | ".join(c) + " |")

if __name__ == "__main__":
    import run_calib as rc
    if "--table" in sys.argv:
        table(rc.BufferPress); sys.exit()
    if "--whatif" in sys.argv:    # 4B TACK 의 기존 라벨로: 예산과 전환 규칙 바닥을 바꾸면 캐시가 얼마나 차나 (정답이 느는지는 돌려 봐야 안다)
        T = [json.loads(l) for l in open(R + "/slm-comparison/result/qwen3-4b/tack.jsonl")]
        print("| 예산 | 전환 규칙 바닥 | 평균 캐시(중앙) | 최대 캐시(가장 큰 실행) | 예산에 닿는 실행 |\n|" + "---|" * 5)
        for budget, tf in ((3000, 8), (16384, 8), (7000, 8), (7000, 32), (7000, 45), (7000, 64), (5000, 45), (5000, 64)):
            v = [capped("tack", r, budget, rc.BufferPress, tfloor=tf) for r in T]
            print(f"| {budget:,} | {tf} | {st.median(x['mean'] for x in v):,.0f} | {max(x['mx'] for x in v):,.0f} | {sum(x['hit'] for x in v)}/12 |")
        sys.exit()
    out = []
    for tag in ("qwen3-1.7b", "qwen3-4b"):
        for l in open(f"{R}/slm-comparison/result/{tag}/thinkv.jsonl"):
            r = json.loads(l); o = thinkv(r["labels"], r["input_len"], r["gen_len"])
            ok = o["end"] == r["cache_len"] and abs(o["mean"] - r["mean_cache_len"]) < 1e-6 and o["nev"] == r["n_evictions"]
            out.append(dict(o, tag=tag, m="thinkv", id=r["id"], gen=r["gen_len"], ok=ok, correct=r["correct"]))
        for l in open(f"{R}/slm-comparison/result/{tag}/tack.jsonl"):
            r = json.loads(l); bands = {}
            for b, lab in r["labels_step"].items():
                o = tack_band(lab, r["input_len"] + 1, rc.BufferPress)   # 이 엔진은 첫 계획 스텝의 캐시가 프롬프트 + 1칸이다 (재생이 기록과 맞는 값)
                o["ok"] = o["end"] == r["cache_len_bands"][b] and abs(o["mean"] - r["mean_cache_bands"][b]) < 1e-6
                bands[b] = dict(o, nlayers=r["band_layers"][b])
            n = sum(v["nlayers"] for v in bands.values())
            agg = {k: sum(v[k] * v["nlayers"] for v in bands.values()) / n for k in ("t_events", "t_drop", "b_steps", "b_drop", "mx", "nev", "end", "mean")}
            fb = [v["first_b"] for v in bands.values() if v["first_b"]]
            out.append(dict(agg, tag=tag, m="tack", id=r["id"], gen=r["gen_len"], ok=all(v["ok"] for v in bands.values()), correct=r["correct"],
                            first_b=min(fb) if fb else None, nbands=len(bands), bands_hit=len(fb), mx_all=max(v["mx"] for v in bands.values()),
                            steps=max(v["steps"] for v in bands.values())))
    json.dump(out, open(R + "/slm-comparison/result/evict_replay.json", "w"))
    print("재생이 기록과 맞는 실행:", sum(o["ok"] for o in out), "/", len(out))
    for o in out:
        print(f"{o['tag'][6:]:5} {o['m']:6} {o['id'][4:]:8} gen {o['gen']:6} | 퇴출 스텝 {o['nev']:8.0f} | T 닫힘 {o['t_events']:6.1f} 번, 줄인 토큰 {o['t_drop']:8.0f} | 예산 스텝 {o['b_steps']:8.1f}, 줄인 토큰 {o['b_drop']:8.0f} | 처음 예산에 닿은 토큰 {o['first_b']} | 최대 캐시 {o.get('mx_all', o['mx']):.0f} | {'맞음' if o['ok'] else '안 맞음'}")
