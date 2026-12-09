"""두 모델의 토크나이저에서 (1) 생성 프롬프트가 <think>로 끝나는지 (2) decode(skip_special_tokens=True)가 생각 꼬리표를 남기는지 본다.
내려받지 않는다(HF_HUB_OFFLINE=1 로 돌린다)."""
import sys

from transformers import AutoTokenizer

for repo in ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "Qwen/Qwen3-1.7B"):
    tok = AutoTokenizer.from_pretrained(repo)
    msg = [{"role": "user", "content": "문제"}]
    prompt = tok.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
    print("==", repo)
    print("  생성 프롬프트의 끝:", repr(prompt[-40:]))
    for t in ("<think>", "</think>"):
        i = tok.convert_tokens_to_ids(t)
        special = t in tok.all_special_tokens
        added = tok.added_tokens_decoder.get(i)
        print(f"  {t}: id={i} all_special_tokens에 있음={special} added.special={getattr(added, 'special', None)}")
    # pilot.py 240줄과 같은 방식: 생성 부분만 잘라 skip_special_tokens=True 로 디코드
    sample = '<think>\n형식은 {"판정": ""} 이다.\n</think>\n\n{"판정": "승인"}'
    ids = tok(sample, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    dec = tok.decode(ids, skip_special_tokens=True)
    print("  디코드 결과:", repr(dec))
    print("  '</think>' 남음:", "</think>" in dec, "| '<think>' 남음:", "<think>" in dec, "| eos 지워짐:", tok.eos_token not in dec)
