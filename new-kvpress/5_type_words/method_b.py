"""방법 5-B · 유형 단어를 우리가 끼워 넣는다: 모델이 토큰을 하나씩 쓰다가 문단이 끝난 자리에서
분류기(방법 4의 탐침)가 '다음은 지금과 다른 유형'이라고 하면 그 유형 단어를 글에 넣고 이어 쓰게 한다.
문단 경계에서만 보므로 토큰마다 유형이 흔들리는 문제를 피한다. 넣은 단어는 모델이 읽으므로 뒤의 글이 달라질 수 있다.

사용: .venv-kvpress/bin/python new-kvpress/5_type_words/method_b.py [--limit 3] [--max-new 2048]   (먼저 4_hidden_probe/probe.py)
결과: result_b.jsonl (문제마다 한 줄: 끼워 넣은 횟수, 문단 수, 유형별 개수, 생성한 글)
"""
import argparse
import functools
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def sample(logits, temperature=0.6, top_p=0.95):
    """저장된 풀이를 만들 때와 같은 방식(온도 0.6, 누적 확률 0.95까지의 후보에서 뽑기)."""
    sp, si = torch.softmax(logits.float() / temperature, -1).sort(descending=True)
    sp[sp.cumsum(-1) - sp > top_p] = 0
    return int(si[torch.multinomial(sp, 1)])


def generate_with_words(model, input_ids, classify, word_ids, is_break, pick, max_new, think_end=None, eos=None):
    """classify(은닉 상태들) → 유형, word_ids[유형] → 넣을 토큰들, is_break(토큰) → 문단이 끝났는가, pick(logits) → 다음 토큰.
    반환 (쓴 토큰 목록(넣은 단어 포함), [(넣은 자리, 유형)]). max_new 는 모델이 고른 토큰 수다."""
    out, marks, typ, thinking, at_break = [], [], None, True, True       # 생각 글의 첫머리도 문단 시작이다
    with torch.no_grad():
        o = model(input_ids, use_cache=True, output_hidden_states=True)

        def read(tokens):
            return model(torch.tensor([tokens], device=input_ids.device), past_key_values=o.past_key_values, use_cache=True,
                         output_hidden_states=True)

        for _ in range(max_new):
            if thinking and at_break:
                t = classify(o.hidden_states)
                if t != typ:
                    typ = t
                    marks.append((len(out), t))
                    out += word_ids[t]
                    o = read(word_ids[t])
            nxt = pick(o.logits[0, -1])
            out.append(nxt)
            if nxt == eos:
                break
            o = read([nxt])
            thinking = thinking and nxt != think_end                     # 생각이 끝난 뒤(답 부분)에는 넣지 않는다
            at_break = is_break(nxt)
    return out, marks


def main():
    sys.path.insert(0, str(HERE.parent))
    import common
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=2048)
    a = ap.parse_args()
    probe, method_a = common.load_py(HERE.parent / "4_hidden_probe/probe.py"), common.load_py(HERE / "method_a.py")
    layer, p = probe.load(HERE.parent / "4_hidden_probe/probe.pt")
    tok, model, dev = common.load_model(attn=False)
    word_ids = {k: tok(method_a.WORDS[t], add_special_tokens=False).input_ids for k, t in enumerate("ERT")}   # 라벨 번호 0 실행, 1 추론, 2 전환
    is_break = functools.lru_cache(None)(lambda t: "\n\n" in tok.decode([t]))
    with (HERE / "result_b.jsonl").open("w") as fo:
        for f in sorted(common.SRC.glob("*.pt"))[:a.limit]:
            r = torch.load(f, weights_only=True)
            prompt = tok.apply_chat_template([{"role": "user", "content": r["problem"] + common.INSTRUCTION}], tokenize=False, add_generation_prompt=True)
            torch.manual_seed(0)
            out, marks = generate_with_words(model, tok(prompt, return_tensors="pt").input_ids.to(dev),
                                             classify=lambda hs: int(probe.predict(p, hs[layer][0, -1:].float().cpu())[0]),
                                             word_ids=word_ids, is_break=is_break, pick=sample, max_new=a.max_new,
                                             think_end=tok.convert_tokens_to_ids("</think>"), eos=tok.eos_token_id)
            text = tok.decode(out)
            row = {"problem": f.stem, "tokens": len(out), "inserted": len(marks), **method_a.compliance(method_a.parse(text))}
            print(row, flush=True)
            fo.write(json.dumps({**row, "marks": marks, "text": text}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
