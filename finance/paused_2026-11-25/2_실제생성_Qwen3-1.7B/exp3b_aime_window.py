"""AIME 기록(R1-8B)에서 끝까지 간 생성마다:
  생각 안에서 처음 값이 채워진 \\boxed{..} 가 나온 토큰 위치(초안), </think> 위치, 최종 답 \\boxed 가 끝난 위치(= 생성 끝)
를 재서, "초안은 나왔지만 최종 답은 아직 없는" 구간의 길이를 본다. 상한이 이 구간에 떨어지면 생각 안 초안이 채점된다."""
import glob
import json
import re
import statistics as st

from transformers import AutoTokenizer

ROOT = "~/dev/thinkv-kvpress"
tok = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
BOX = re.compile(r"\\boxed\{[^{}]+\}")


def ntok(s):
    return len(tok(s, add_special_tokens=False)["input_ids"])


rows = []
for f in sorted(glob.glob(f"{ROOT}/thinkv/result/result_s*/*.jsonl")):
    name = f.split("/")[-1][:-6]
    for line in open(f):
        if not line.strip():
            continue
        r = json.loads(line)
        out = r["output"]
        if "</think>" not in out:
            continue
        think, _, tail = out.rpartition("</think>")
        m = BOX.search(think)
        mt = None
        for mt in BOX.finditer(tail):
            pass
        rows.append(dict(setting=name, gen=r["gen_len"], trunc=r["truncated"],
                         draft=ntok(think[:m.end()]) if m else None, close=ntok(think),
                         final=ntok(think) + 1 + ntok(tail[:mt.end()]) if mt else None))
print("끝까지 생각을 닫은 생성:", len(rows))
with_draft = [r for r in rows if r["draft"] is not None]
print("그중 생각 안에 값이 채워진 \\boxed 초안이 있는 것:", len(with_draft))
win = [(r["final"] or r["gen"]) - r["draft"] for r in with_draft]
gap_close = [r["close"] - r["draft"] for r in with_draft]
after = [(r["final"] or r["gen"]) - r["close"] for r in with_draft]
print("초안 → </think> 까지 토큰: 중앙값", st.median(gap_close), "최소", min(gap_close), "최대", max(gap_close))
print("</think> → 최종 답 끝까지 토큰: 중앙값", st.median(after), "최소", min(after), "최대", max(after))
print("초안 → 최종 답 끝까지(상한이 여기 떨어지면 초안이 채점되는 구간): 중앙값", st.median(win), "최소", min(win), "최대", max(win))
frac = [w / r["gen"] for w, r in zip(win, with_draft)]
print("그 구간이 생성 길이에서 차지하는 비율: 중앙값 %.3f 최대 %.3f" % (st.median(frac), max(frac)))
hit = [r for r in with_draft if r["draft"] < 8000 <= (r["final"] or r["gen"])]
print("상한 8000이 그 구간 안에 떨어지는 생성:", len(hit), "/", len(rows), [(r["setting"], r["draft"], r["close"], r["final"], r["gen"]) for r in hit])
for r in sorted(with_draft, key=lambda r: -((r["final"] or r["gen"]) - r["draft"]))[:6]:
    print("   ", r)
