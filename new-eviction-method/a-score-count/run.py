"""a-score-count 실행기 (GPU 서버용). 한 줄 = 한 생성, {out}/a_score_count.jsonl 에 바로 붙인다. 끝난 (문제, 시드)는 건너뛴다.

  python new-eviction-method/a-score-count/run.py --smoke              # 3~4분: 장치 검사 + 짧은 생성으로 퇴출까지 돌려 본다 (저장 안 함)
  python new-eviction-method/a-score-count/run.py --budget 1024        # 무압축이 맞힌 AIME 8문제, 시드 0
  python new-eviction-method/a-score-count/run.py --budget 2000 --shard 0/2 --out <폴더>

숫자·방식(--evict-block, --phi, --frac, --layer, --shared)을 바꿔 돌릴 때는 --out 을 다르게 줄 것(같은 파일에 섞이면 끝난 문제로 보고 건너뛴다).
프롬프트·샘플링(0.6/0.95)·채점은 thinkv/eval/baseline.py 의 baseline() 과 같다. 그 함수는 캐시를 넘겨받지 못해 생성 부분만 옮겼다.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "thinkv/eval")]

import torch  # noqa: E402
from math_verify import parse, verify  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import asc  # noqa: E402
import run_e4  # noqa: E402  problems(), finished()
from baseline import get_device, sync_device  # noqa: E402
from thinkv.quant import fq_nvfp4  # noqa: E402

SETTING = "a_score_count"
IDS = "aime2024/64,aime2024/66,aime2024/68,aime2024/69,aime2024/71,aime2024/72,aime2024/75,aime2024/76"   # 무압축이 맞힌 8문제


def selfcheck(device):
    """이 장치에서 실제 4비트 저장을 푼 값이 기존 가짜 양자화(fq_nvfp4)와 비트까지 같은지. 다르면 모델을 올리기 전에 멈춘다."""
    x = torch.randn(4, 8, 16, 128, device=device, dtype=torch.bfloat16)
    x[0, 0, :, :3] = 0
    for axis in (-2, -1):
        got = asc.roundtrip(x, axis)
        for l in range(len(x)):
            assert torch.equal(got[l:l + 1], fq_nvfp4(x[l:l + 1], axis)), f"4비트 저장이 fq_nvfp4 와 다르다 (axis {axis}, {device})"
    print(f"4비트 저장 검사 통과 ({device})", flush=True)


def solve(item, tok, model, device, max_new, seed, **cfg):
    msg = [{"role": "user", "content": item["question"] + "\nPlease reason step by step."}]
    enc = tok(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(device)
    n_in = enc.input_ids.shape[1]
    cache = asc.PoolCache(model.config.num_hidden_layers, max_new, **cfg)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()

    sync_device(device)
    start = time.perf_counter()
    torch.manual_seed(seed)
    with torch.no_grad(), asc.use(cache):
        out = model.generate(enc["input_ids"], past_key_values=cache, max_new_tokens=max_new, do_sample=True,
                             temperature=0.6, top_p=0.95, eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id,
                             attention_mask=enc["attention_mask"], return_dict_in_generate=True)
    sync_device(device)
    seconds = time.perf_counter() - start

    seq = out.sequences[0]
    gen_len = len(seq) - n_in
    text = tok.decode(seq[n_in:], skip_special_tokens=True)
    r = dict(id=item["unique_id"], press=SETTING, setting=SETTING, correct=bool(verify(parse(f"${item['answer']}$"), parse(text))),
             gen_len=gen_len, truncated=seq[-1].item() != tok.eos_token_id, seconds=seconds, tok_per_s=gen_len / seconds,
             seed=seed, input_len=n_in, max_new_tokens=max_new, budget=cfg["budget"], config=cfg, **cache.summary())
    if device == "cuda":                       # 생성하는 동안 GPU 에 더 잡힌 최대치 (캐시 + 계산 중간값). 재는 도구가 기록을 지우므로 그쪽이 챙긴 값과 합친다
        r["cuda_peak_mib"] = (max(cache.meter.top, torch.cuda.max_memory_allocated()) - before) / 2**20
    r["output"] = text                         # 생성 텍스트: 나중에 품질을 직접 읽어 보려고 저장한다
    return r


def cost(r):
    """퇴출 대상을 고르는 비용 한 줄 (run_thinkv.py 도 쓴다). 시간은 구간별 합을 생성 토큰 수로 나눈 것."""
    s, n = r["select_s"], max(r["gen_len"], 1)
    parts = " ".join(f"{k} {1000 * v / n:.3f}" for k, v in s.items())
    return (f"고르기 {1000 * sum(s.values()) / n:.3f}ms/토큰 (전체 시간의 {sum(s.values()) / r['seconds']:.1%}; {parts}) "
            f"들고 있는 것 {sum(r['select_bytes'].values()) / 1024:.1f}KiB, 고르는 동안 잠깐 {max(r['select_peak_bytes'].values(), default=0) / 1024:.0f}KiB")


def line(r):
    return (f"{SETTING} b{r['budget'] or 0} seed{r['seed']} {r['id']:14s} ok={r['correct']!s:5s} gen={r['gen_len']:5d} cache={r['cache_len']:5d} "
            f"{r['seconds']:.0f}s {r['tok_per_s']:.1f}tok/s evict={r['n_evictions']} kv={r['kv_alloc_mib']:.0f}/{r['kv_full_mib']:.0f}MiB | {cost(r)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=1024, help="캐시에 남길 토큰 수 상한(프롬프트 포함). 0 = 퇴출 끔(실제 4비트 저장만)")
    ap.add_argument("--evict-block", type=int, default=128, help="한 번에 버리는 토큰 수")
    ap.add_argument("--phi", default="0.10,0.65", help="희소도 범위. 첫 값 이하면 --frac 의 첫 값, 둘째 값 이상이면 둘째 값, 사이는 직선")
    ap.add_argument("--frac", default="0.25,0.05", help="한 스텝에 세는 비율: 희소도가 낮을 때, 높을 때")
    ap.add_argument("--layer", type=int, default=24, help="희소도를 재는 층")
    ap.add_argument("--shared", action="store_true", help="층 평균 점수 하나로 세어 모든 층이 같은 토큰을 버린다 (기본: 층마다 따로)")
    ap.add_argument("--ids", default=IDS, help="풀 문제 (쉼표로)")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--shard", default="0/1", help="k/N: 고른 문제 중 k번째부터 N개마다")
    ap.add_argument("--max-new", type=int, default=32768)
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    ap.add_argument("--out", default="", help="기본: 이 폴더의 result/b{예산}")
    ap.add_argument("--smoke", action="store_true", help="짧게 한 번(저장 안 함): 예산 512, 64개씩 버림, 900토큰")
    a = ap.parse_args()

    def pair(s):
        return tuple(map(float, s.split(",")))

    cfg = dict(budget=a.budget or None, evict_block=a.evict_block, phi=pair(a.phi), frac=pair(a.frac), layer=a.layer,
               shared=a.shared)
    device = get_device()
    selfcheck(device)
    items = [p for p in run_e4.problems() if p["unique_id"] in a.ids.split(",")]
    k, n = map(int, a.shard.split("/"))
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map=device, attn_implementation=asc.NAME)

    if a.smoke:
        r = solve(items[0], tok, model, device, 900, 0, **{**cfg, "budget": 512, "evict_block": 64})
        print(line(r), flush=True)
        json.dumps(r)                          # 결과 한 줄을 여기서 만들어 본다 (본 실행의 첫 저장에서 처음 터지지 않게)
        assert r["n_evictions"] > 0 and r["max_cache_len"] <= 512, "퇴출이 안 일어났거나 예산을 넘었다"
        if items[0]["unique_id"] == "aime2024/64" and a.layer == 24:
            # 첫 퇴출(416스텝) 전까지는 양자화만 한 기존 실행과 같은 계산이다. 같은 GPU·같은 torch 라면 값도 같아야 한다
            print("희소도 128스텝 평균, 앞 3개:", r["phi_mean_128"][:3], "| 기존 uniform4 실행(같은 문제·시드): [0.0856, 0.2514, 0.2858]", flush=True)
        return print("시험 실행 통과", flush=True)

    out = Path(a.out or HERE / "result" / f"b{a.budget}")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{SETTING}.jsonl"
    lo, _, hi = a.seeds.partition("-")
    for seed in range(int(lo), int(hi or lo) + 1):
        done = run_e4.finished(path)
        for item in items[k::n]:
            if (item["unique_id"], seed) in done:
                continue
            r = solve(item, tok, model, device, a.max_new, seed, **cfg)
            with path.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(line(r), flush=True)


if __name__ == "__main__":
    main()
