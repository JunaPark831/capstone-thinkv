"""진짜 모델이 진짜 프롬프트에서 생각 안에 grade()의 정규식에 걸리는 글을 쓰는지 본다.

프롬프트 조립과 샘플링 설정(시드, do_sample, 0.6, 0.95)은 pilot.main()과 같다. 다른 점은 둘이다.
  - 어텐션 구현은 transformers 기본값이다(pilot은 eager_sparsity). 같은 가중치이므로 글의 성격은 같지만 토큰이 똑같이 나오지는 않는다.
  - 프롬프트를 1024토큰씩 나눠 먼저 넣는다(Mac 메모리 때문). 결과 분포는 같다.
생성 토큰을 256개마다 파일로 떨궈, 중간에 멈춰도 그때까지의 글을 볼 수 있다.

  HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 .venv-kvpress/bin/python exp4_real.py <모델 경로> <문제 id> <시드> <max_new> <결과 폴더>
"""
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = "~/dev/thinkv-kvpress"
sys.path[:0] = [ROOT + "/finance/gpu"]
import pilot
import ragdb

repo, case_id, seed, max_new, outdir = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
outdir.mkdir(parents=True, exist_ok=True)
tag = f"{Path(repo).name}_{case_id}_s{seed}"
c = {c["id"]: c for c in pilot.load_cases()}[case_id]
ans = pilot.solve(c)
embed = ragdb.Embedder()
with ragdb.connect() as conn:
    hit = ragdb.retrieve(conn, embed, c["memo"], pilot.ASK)
del embed
dev = "mps"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map=dev)
msg = [{"role": "user", "content": f"{ragdb.render(hit['chunks'])}\n\n{c['memo']}\n\n{pilot.ASK}"}]      # pilot.py 223줄과 같다
ids = tok.apply_chat_template(msg, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(dev)
P = ids["input_ids"].shape[1]
print(f"{tag}: 입력={P}", flush=True)


class Saver:
    """generate가 토큰을 낼 때마다 받아 적는다."""

    def __init__(self):
        self.new, self.first, self.t0 = [], True, time.perf_counter()

    def put(self, value):
        if self.first:                    # 첫 호출은 프롬프트
            self.first = False
            return
        self.new += value.flatten().tolist()
        if len(self.new) % 256 == 0:
            self.dump()
            print(f"  {len(self.new)}토큰 {time.perf_counter() - self.t0:.0f}s", flush=True)

    def dump(self):
        (outdir / f"{tag}.partial.json").write_text(json.dumps({"input_len": P, "new_ids": self.new}))

    def end(self):
        self.dump()


t = time.perf_counter()
past = None
with torch.no_grad():
    for s in range(0, P - 1, 1024):       # 마지막 토큰은 generate에 남긴다
        e = min(s + 1024, P - 1)
        past = model(input_ids=ids["input_ids"][:, s:e], past_key_values=past, use_cache=True).past_key_values
print(f"  프롬프트 넣기 {time.perf_counter() - t:.0f}s", flush=True)
saver = Saver()
torch.manual_seed(seed)
with torch.no_grad():
    g = model.generate(**ids, past_key_values=past, max_new_tokens=max_new, do_sample=True, temperature=0.6, top_p=0.95,
                       pad_token_id=tok.eos_token_id, return_dict_in_generate=True, streamer=saver)
sec = time.perf_counter() - t
seq = g.sequences[0]
eos = model.generation_config.eos_token_id
eos = eos if isinstance(eos, list) else [eos]
text = tok.decode(seq[P:], skip_special_tokens=True)          # pilot.py 240줄과 같다
ok, got = pilot.grade(text, ans)
row = {"id": case_id, "model": repo, "seed": seed, "input_len": P, "gen_len": len(seq) - P, "max_new": max_new,
       "truncated": seq[-1].item() not in eos, "seconds": round(sec, 1), "parsed": got is not None, "ok": ok,
       "n_ok": sum(ok.values()), "answer": ans, "got": got, "think_closed": "</think>" in text,
       "new_ids": seq[P:].tolist(), "output": text}
(outdir / f"{tag}.json").write_text(json.dumps(row, ensure_ascii=False))
print(f"{tag}: 입력={P} 생성={row['gen_len']} 잘림={row['truncated']} JSON={row['parsed']} 맞은항목={row['n_ok']}/11 "
      f"판정={ok.get('판정')} think_closed={row['think_closed']} {sec:.0f}s", flush=True)
