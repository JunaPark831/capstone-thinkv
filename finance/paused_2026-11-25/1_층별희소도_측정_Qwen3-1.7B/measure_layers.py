"""압축 없이(fullkv) 생성하면서 모든 층의 희소도(thinkv.press.phi_win256_mid 그대로)를 디코딩 스텝마다 잰다.
pilot.py 와 같은 프롬프트(검색 포함), 같은 샘플링. 저장소는 읽기만 한다.

  python measure_layers.py <모델 경로 또는 이름> <문제 id> <max_new> <출력.pt> [chunk]
"""
import sys
import time

ROOT = "~/dev/thinkv-kvpress"
sys.path[:0] = [ROOT, ROOT + "/finance/gpu", ROOT + "/thinkv/eval"]
import torch
from transformers import AttentionInterface, AttentionMaskInterface, AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.masking_utils import eager_mask
from transformers.models.llama.modeling_llama import eager_attention_forward

import thinkv.press as tp          # phi_win256_mid 를 그대로 쓴다
import pilot
import ragdb

repo, case_id, max_new, out_path = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
chunk = int(sys.argv[5]) if len(sys.argv) > 5 else 1024

ON = [False]
PHI = {}      # 층 -> [희소도]
STD = {}      # 층 -> [창 안 로짓의 위치 방향 표준편차(질의 헤드 평균)]
TOP = {}      # 층 -> [창 안 (최댓값 - 평균) 로짓, 질의 헤드 평균]


def attn_all(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    out, w = eager_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
    if ON[0] and query.shape[2] == 1:
        l = module.layer_idx
        PHI.setdefault(l, []).append(tp.phi_win256_mid(query, key, scaling).float())
        n = key.shape[2]
        g = n - 1
        lo, hi = max(4, g - 255), g - 8
        H, Hkv = query.shape[1], key.shape[1]
        s = ((query[0, :, 0].view(Hkv, H // Hkv, -1) @ key[0, :, lo:hi + 1].transpose(-1, -2)) * scaling).float()
        STD.setdefault(l, []).append(s.std(-1).mean())
        TOP.setdefault(l, []).append((s.amax(-1) - s.mean(-1)).mean())
    return out, w


AttentionInterface.register("eager_phi_all", attn_all)
AttentionMaskInterface.register("eager_phi_all", eager_mask)

dev = "cuda" if torch.cuda.is_available() else "mps"
cases = {c["id"]: c for c in pilot.load_cases()}
c = cases[case_id]
embed = ragdb.Embedder()
with ragdb.connect() as conn:
    hit = ragdb.retrieve(conn, embed, c["memo"], pilot.ASK)
del embed

tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map=dev, attn_implementation="eager_phi_all")
cfg = model.config
print("model", repo, "layers", cfg.num_hidden_layers, "heads", cfg.num_attention_heads, "kv_heads", cfg.num_key_value_heads,
      "has q_norm", hasattr(model.model.layers[0].self_attn, "q_norm"), flush=True)
msg = [{"role": "user", "content": f"{ragdb.render(hit['chunks'])}\n\n{c['memo']}\n\n{pilot.ASK}"}]
ids = tok.apply_chat_template(msg, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(dev)
P = ids["input_ids"].shape[1]
print("P", P, flush=True)

t = time.perf_counter()
cache = DynamicCache(config=model.config)
with torch.no_grad():
    for a in range(0, P - 1, chunk):                 # 앞 P-1 토큰을 잘라서 넣는다(큰 어텐션 행렬을 피한다)
        b = min(a + chunk, P - 1)
        model(input_ids=ids["input_ids"][:, a:b], past_key_values=cache, use_cache=True)
print("prefill", round(time.perf_counter() - t, 1), "s, cache", cache.layers[0].keys.shape, flush=True)

torch.manual_seed(0)
ON[0] = True
t = time.perf_counter()
with torch.no_grad():
    g = model.generate(**ids, past_key_values=cache, max_new_tokens=max_new, do_sample=True, temperature=0.6, top_p=0.95,
                       pad_token_id=tok.eos_token_id, return_dict_in_generate=True)
sec = time.perf_counter() - t
seq = g.sequences[0]
text = tok.decode(seq[P:], skip_special_tokens=True)
n_new = len(seq) - P
print("gen", n_new, "tokens", round(sec, 1), "s", round(n_new / sec, 2), "tok/s", flush=True)
L = sorted(PHI)
# 첫 기록은 프롬프트 마지막 토큰의 forward 라 뺀다(프레스의 디코딩 스텝과 맞춘다)
torch.save({"repo": repo, "case": case_id, "P": P, "gen_len": n_new, "layers": L,
            "phi": torch.stack([torch.stack(PHI[l][1:]) for l in L]).cpu(),
            "std": torch.stack([torch.stack(STD[l][1:]) for l in L]).cpu(),
            "top": torch.stack([torch.stack(TOP[l][1:]) for l in L]).cpu(),
            "text": text}, out_path)
print("saved", out_path, "steps", len(PHI[L[0]]) - 1)
print(text[:600])
