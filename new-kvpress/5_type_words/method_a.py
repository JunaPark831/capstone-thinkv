"""방법 5-A · 유형 단어를 모델이 스스로 쓴다: 지시문을 붙여 풀게 하고, 생각 글의 문단이 유형 단어로 시작하는 비율을 센다.
파인튜닝 없이 되는지 보는 빠른 확인이라 기본값은 3문제 × 2048토큰이다(풀이를 끝까지 쓰지 않는다).

사용: .venv-kvpress/bin/python new-kvpress/5_type_words/method_a.py [--limit 3] [--max-new 2048]
결과: result_a.jsonl (문제마다 한 줄: 문단 수, 유형 단어를 붙인 비율, 유형별 개수, 생성한 글)
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORDS = {"R": "Reasoning:", "E": "Execution:", "T": "Transition:"}
INSTRUCTION_A = ("\nWhile you think, begin every paragraph with exactly one of these labels: "
                 "'Reasoning:' when you plan or analyse, 'Execution:' when you carry out a calculation or a planned step, "
                 "'Transition:' when you doubt, backtrack or switch to another approach.")


def parse(text):
    """생각 글(</think> 앞)을 빈 줄로 문단을 나눠 (유형 또는 None, 글자 수) 목록으로."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text.split("</think>")[0]) if p.strip()]
    return [(next((t for t, w in WORDS.items() if p.startswith(w)), None), len(p)) for p in paras]


def compliance(segs):
    lab = [t for t, _ in segs if t]
    return {"paragraphs": len(segs), "labelled_share": len(lab) / max(len(segs), 1), "counts": {t: lab.count(t) for t in WORDS if t in lab}}


def main():
    import torch
    sys.path.insert(0, str(HERE.parent))
    import common
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=2048)
    a = ap.parse_args()
    tok, model, dev = common.load_model(attn=False)
    with (HERE / "result_a.jsonl").open("w") as fo:
        for f in sorted(common.SRC.glob("*.pt"))[:a.limit]:
            r = torch.load(f, weights_only=True)
            prompt = tok.apply_chat_template([{"role": "user", "content": r["problem"] + common.INSTRUCTION + INSTRUCTION_A}],
                                             tokenize=False, add_generation_prompt=True)
            ids = tok(prompt, return_tensors="pt").input_ids.to(dev)
            torch.manual_seed(0)
            with torch.no_grad():
                gen = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=a.max_new, do_sample=True,
                                     temperature=0.6, top_p=0.95, pad_token_id=tok.eos_token_id)
            text = tok.decode(gen[0, ids.shape[1]:])
            row = {"problem": f.stem, "tokens": gen.shape[1] - ids.shape[1], "finished_thinking": "</think>" in text, **compliance(parse(text))}
            print(row, flush=True)
            fo.write(json.dumps({**row, "text": text}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
