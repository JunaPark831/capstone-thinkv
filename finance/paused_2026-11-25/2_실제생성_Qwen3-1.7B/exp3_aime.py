"""앞선 AIME 실험 기록(thinkv/result, R1-8B)에서
(1) 8,000토큰을 넘긴 생성이 몇 번인가 — 이번 실행의 상한(--max-new 8000)에서 잘렸을 생성
(2) 8,000토큰 시점까지 </think>가 나왔는가 — 그 시점에 잘렸다면 최종 답이 있었겠는가
(3) 8,000토큰 시점까지의 생각 안에 답 형식(\\boxed{...})이 이미 나왔는가 — 생각 안에서 형식·초안을 적는 빈도의 근사
를 센다. 토큰 수는 같은 토크나이저로 다시 세서 앞 8,000토큰만 잘라 본다."""
import glob
import json
import re
import sys

from transformers import AutoTokenizer

ROOT = "~/dev/thinkv-kvpress"
tok = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
CAP = 8000
tot = {}
for f in sorted(glob.glob(f"{ROOT}/thinkv/result/result_s*/*.jsonl")):
    name = f.split("/")[-1][:-6]
    for line in open(f):
        if not line.strip():
            continue
        r = json.loads(line)
        t = tot.setdefault(name, dict(n=0, over=0, over_noclose=0, over_boxed_in_think=0, over_boxed_filled=0,
                                      full_trunc=0, full_trunc_noclose=0, full_trunc_boxed=0, full_trunc_correct=0,
                                      draft_in_think=0, closed=0))
        t["n"] += 1
        out = r["output"]
        # 원래 실행(상한 32768)에서 잘린 것: 생각이 안 닫혔는데도 \boxed 가 있었는가, 그게 정답으로 채점됐는가
        if r["truncated"]:
            t["full_trunc"] += 1
            if "</think>" not in out:
                t["full_trunc_noclose"] += 1
                t["full_trunc_boxed"] += bool(re.search(r"\\boxed\{[^{}]+\}", out))
                t["full_trunc_correct"] += bool(r["correct"])
        # 끝까지 간 것 가운데, 생각 안에 이미 채워진 \boxed{값} 이 있는 것 (= 생각 안 초안)
        if "</think>" in out:
            t["closed"] += 1
            think = out.rpartition("</think>")[0]
            t["draft_in_think"] += bool(re.search(r"\\boxed\{[^{}]+\}", think))
        if r["gen_len"] > CAP:
            t["over"] += 1
            ids = tok(out, add_special_tokens=False)["input_ids"][:CAP]
            head = tok.decode(ids)
            if "</think>" not in head:
                t["over_noclose"] += 1
                t["over_boxed_in_think"] += "\\boxed" in head
                t["over_boxed_filled"] += bool(re.search(r"\\boxed\{[^{}]+\}", head))
for name, t in tot.items():
    print(f"{name:9s} 생성 {t['n']:2d}번 | 8000토큰 넘김 {t['over']:2d} → 그 시점에 </think> 없음 {t['over_noclose']:2d}"
          f" → 그 생각 안에 \\boxed 언급 {t['over_boxed_in_think']:2d}, 값이 채워진 \\boxed{{..}} {t['over_boxed_filled']:2d}"
          f" || 원래 상한(32768)에서 잘림 {t['full_trunc']:2d}, 그중 </think> 없음 {t['full_trunc_noclose']:2d},"
          f" 그 생각 안에 채워진 \\boxed {t['full_trunc_boxed']:2d}, 그중 정답으로 채점 {t['full_trunc_correct']:2d}"
          f" || 끝까지 간 {t['closed']:2d}번 중 생각 안에 채워진 \\boxed {t['draft_in_think']:2d}")
