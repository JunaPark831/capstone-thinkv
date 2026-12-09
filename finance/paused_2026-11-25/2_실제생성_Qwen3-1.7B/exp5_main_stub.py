"""고치지 않은 pilot.main()을 끝까지 돌려, 결과 줄과 화면 줄에 무엇이 적히는지 본다.
LLM만 가짜다(미리 정한 글을 토큰으로 바꿔 max_new_tokens에서 자르는 generate). 토크나이저, 채팅 틀, DB 검색, 디코드, grade(), 결과 줄 쓰기는 전부 진짜 코드다.
가짜 글은 실험자가 쓴 것이다: 모델이 실제로 이렇게 쓴다는 증거가 아니라, 이렇게 쓰였을 때 pilot.py가 무엇을 기록하는지의 증거다.

  HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 .venv-kvpress/bin/python exp5_main_stub.py <결과 폴더>
"""
import json
import sys
from types import SimpleNamespace

import torch
import transformers

ROOT = "~/dev/thinkv-kvpress"
sys.path[:0] = [ROOT + "/finance/gpu"]
import pilot

OUT = sys.argv[1]
CASES = pilot.load_cases()
ANS = [pilot.solve(c) for c in CASES]
FORMAT = pilot.ASK.split("\n\n")[-1]
FILL = "다음으로 1개월 평균종가, 1주일 평균종가, 최근일 종가를 산술평균하면 기준시가가 나온다. 조정률을 다시 확인한다. " * 80


def answer_json(a):
    return json.dumps({k: v for k, v in a.items() if k != "근거"}, ensure_ascii=False)


def canned(i, open_tag):
    """문제 순서 i에 따라 가짜 생성 글을 돌려준다. open_tag: Qwen3는 출력이 <think>로 시작하고, R1-8B는 프롬프트에 이미 있다."""
    if i == 0:      # 생각 안에서 출력 형식만 되뇌고 계산을 이어가다 상한에서 잘림
        return f"{open_tag}Okay, I need to review this merger. The final output must be one JSON like {FORMAT}\n{FILL}", False
    if i == 1:      # 생각 안의 초안이 정답과 같고, 검산을 이어가다 상한에서 잘림
        return f"{open_tag}계산을 마쳤다. 초안: {answer_json(ANS[1])}\n검산한다. {FILL}", False
    # 대조: 생각을 닫고 최종 답을 낸 뒤 EOS
    return f"{open_tag}짧게 계산했다.\n</think>\n\n{answer_json(ANS[2])}", True


class Stub:
    def __init__(self, repo):
        self.repo = repo
        self.tok = transformers.AutoTokenizer.from_pretrained(repo)
        self.generation_config = transformers.GenerationConfig.from_pretrained(repo)
        tail = self.tok.apply_chat_template([{"role": "user", "content": "x"}], add_generation_prompt=True, tokenize=False)
        self.open_tag = "" if tail.rstrip().endswith("<think>") else "<think>\n"
        self.calls = 0

    def generate(self, input_ids=None, attention_mask=None, max_new_tokens=None, **kw):
        text, finished = canned(self.calls % len(CASES), self.open_tag)
        self.calls += 1
        new = self.tok(text, add_special_tokens=False)["input_ids"]
        eos = self.generation_config.eos_token_id
        if finished:
            new = new + [eos[0] if isinstance(eos, list) else eos]
        new = new[:max_new_tokens]                                   # 상한: 진짜 generate와 같이 여기서 끊는다
        seq = torch.cat([input_ids, torch.tensor([new], device=input_ids.device)], dim=1)
        keys = torch.zeros(1, 1, seq.shape[1] - 1, 1)
        return SimpleNamespace(sequences=seq, past_key_values=SimpleNamespace(layers=[SimpleNamespace(keys=keys)]))


transformers.AutoModelForCausalLM.from_pretrained = staticmethod(lambda repo, **kw: Stub(repo))
sys.argv = ["pilot.py", "--settings", "small_fullkv,8b_fullkv", "--max-new", "600", "--out", OUT]
pilot.main()
