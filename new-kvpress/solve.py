"""ThinKV가 틀린 AIME 두 문제(2024년 61번, 64번)를 새 방법의 유형 라벨로 압축하면서 푼다.
압축은 3단계 ThinKV 와 같다(유형별 양자화 + 예산 1024 퇴출, 시드 0, 최대 32768토큰). 바뀌는 것은 구간 라벨을 정하는 방법뿐(press.py).

사용: HF_HUB_OFFLINE=1 .venv-kvpress/bin/python -I new-kvpress/solve.py [--methods 1,5a,3,2,4,5b] [--problems aime2024/64] [--seeds 0,1] [--cal aime]
      [--max-new 32768] [--no-smoke]
결과: 방법 폴더마다 solve.jsonl (방법 5는 solve_a.jsonl · solve_b.jsonl). 이미 푼 (방법, 문제)는 건너뛴다.
본 실행 전에 첫 문제를 300토큰만 풀어 여섯 경로가 도는지 먼저 본다(저장하지 않음).

방법 1~3의 레이어와 값→유형 순서(order)는 --cal 로 고른다. 정하는 규칙은 같다: 위치 추세를 뺀 AUC 가 가장 벌어진 레이어, 키워드 라벨별 중앙값이 낮은 유형부터.
  s1k  : 기록된 s1K 두 문제(0000, 0001, 38,258토큰). 결과 파일 solve.jsonl
  aime : 압축 없이 맞힌 AIME 풀이 8개 중 **지금 풀 문제를 뺀 나머지**에서 그때그때 정한다(aime_config). 푸는 문제를 보고 정하지 않기 위해서다.
         결과 파일 solve_calaime.jsonl. 64번의 경우 어텐션 거리 레이어 31·TER, 문제 본문 비중 레이어 31·ETR, 엔트로피 ERT.
두 곳에서 순서가 서로 달랐다(README 상태 절). 방법 4·5-B 의 분류기도 --cal 에 따라 probe.pt / probe_aime.pt 를 쓴다(probe_aime.pt 는 64번도 보고 학습한 것).
"""
import argparse
import functools
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "thinkv/eval")]
import common  # noqa: E402
import run_e4  # noqa: E402  (3단계 러너: 문제 고르기, 로그 요약)
from baseline import baseline, get_device  # noqa: E402  (프롬프트·샘플링 0.6/0.95·채점)
from press import Inserter, NewPress  # noqa: E402

PROBLEMS = ["aime2024/61", "aime2024/64"]          # calib-v2 실행(희소도 라벨, 3분위수 경계)에서 틀린 두 문제
METHODS = {
    "1": ("1_attention_distance/solve", dict(source="attention_distance")),
    "2": ("2_prompt_mass/solve", dict(source="prompt_mass")),
    "3": ("3_next_token_entropy/solve", dict(source="entropy")),
    "4": ("4_hidden_probe/solve", dict(source="probe")),
    "5a": ("5_type_words/solve_a", dict(source="words")),
    "5b": ("5_type_words/solve_b", dict(source="words")),
}
CAL = {"s1k": {"1": dict(layer=29, order="RTE"), "2": dict(layer=0, order="RTE"), "3": dict(order="RTE")}, "aime": {}}
SIGNAL = {"1": ("1_attention_distance", "recent64"), "2": ("2_prompt_mass", "prompt"), "3": ("3_next_token_entropy", "entropy")}


@functools.lru_cache(None)
def aime_config(key, pid, tok):
    """방법 1~3: 문제 pid 를 뺀 AIME 기록(run.py record --set aime)에서 레이어와 값→유형 순서를 정한다."""
    import numpy as np
    name, chan = SIGNAL[key]
    recs = [torch.load(f, weights_only=True) for f in sorted((HERE / name / "data_aime").glob("*.pt")) if f.stem != pid.replace("/", "_")]
    labs = [common.keyword_labels(tok, r["token_ids"])[0] for r in recs]
    ci = recs[0]["channels"].index(chan)
    vals = [r["values"][ci].float().numpy().astype(np.float64) for r in recs]
    vals = [v if v.ndim == 2 else v[None] for v in vals]                      # (레이어, 스텝)
    def far(layer):                                                            # 위치 추세를 뺀 AUC 가 0.5 에서 가장 먼 유형 쌍
        s = common.summarize([v[layer] for v in vals], labs)
        return max(abs((s[p]["detrended"] or 0.5) - 0.5) for p in common.PAIRS)
    layer = max(range(vals[0].shape[0]), key=far)
    x, lab = np.concatenate([v[layer] for v in vals]), np.concatenate(labs)
    med = {t: float(np.median(x[lab == k])) for k, t in enumerate("ERT")}
    cfg = dict(order="".join(sorted(med, key=med.get)))
    return cfg if key == "3" else dict(cfg, layer=layer)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="1,5a,3,2,4,5b")
    ap.add_argument("--max-new", type=int, default=32768)
    ap.add_argument("--cal", default="s1k", choices=list(CAL))
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--problems", default=",".join(PROBLEMS))
    ap.add_argument("--no-smoke", action="store_true", help="300토큰 시험을 건너뛴다")
    a = ap.parse_args()
    device = get_device()
    tok = AutoTokenizer.from_pretrained(common.MODEL)
    model = AutoModelForCausalLM.from_pretrained(common.MODEL, dtype=torch.bfloat16, device_map=device, attn_implementation="eager_sparsity")
    probs = [p for p in run_e4.problems() if p["unique_id"] in a.problems.split(",")]
    assert len(probs) == len(a.problems.split(",")), probs
    probe, method_a = common.load_py(HERE / "4_hidden_probe/probe.py"), common.load_py(HERE / "5_type_words/method_a.py")
    hidden_layer, p = probe.load(HERE / ("4_hidden_probe/probe.pt" if a.cal == "s1k" else f"4_hidden_probe/probe_{a.cal}.pt"))
    decode = functools.lru_cache(None)(lambda t: tok.decode([t]))
    word_ids = {t: tok(w, add_special_tokens=False).input_ids for t, w in method_a.WORDS.items()}

    def classify(h):
        return "ERT"[int(probe.predict(p, h[None].float().cpu())[0])]

    def solve(key, item, max_new, seed=0):
        kw = dict(METHODS[key][1], **(aime_config(key, item["unique_id"], tok) if a.cal == "aime" and key in SIGNAL else CAL[a.cal].get(key, {})))
        if key in ("4", "5b"):
            kw.update(classify=classify, hidden_layer=hidden_layer)
        if key in ("5a", "5b"):
            kw.update(decode=decode)
        press = NewPress(seed=seed, quant="tbq", budget=1024, **kw)
        if key == "5a":
            item = dict(item, question=item["question"] + method_a.INSTRUCTION_A)
        if key == "5b":
            ins = Inserter(press, word_ids, is_break=lambda t: "\n\n" in decode(t), think_end=tok.convert_tokens_to_ids("</think>"))
            model.generate = functools.partial(type(model).generate, model, logits_processor=LogitsProcessorList([ins]))
        try:
            r = baseline(item, tok, model, device, max_new, seed, press=press, press_name=f"new_{key}")
        finally:
            if key == "5b":
                del model.generate
        r.update(setting=f"new_{key}", cal=a.cal, config={k: v for k, v in kw.items() if isinstance(v, (str, int))}, correct=bool(r["correct"]),
                 **run_e4.log_summary(press))
        if key in ("5a", "5b"):
            r.update(method_a.compliance(method_a.parse(r["output"])))
        if key == "5b":
            r["inserted"] = ins.marks
        return r

    keys = a.methods.split(",")
    for key in [] if a.no_smoke else keys:             # 짧은 시험: 저장하지 않는다
        r = solve(key, probs[0], 300)
        print(f"시험 {key:2s} 300토큰 {r['seconds']:.0f}초 라벨 {r['labels']} " + (f"문단 {r['paragraphs']} 단어 붙인 비율 {r['labelled_share']:.2f} " if "paragraphs" in r else "")
              + (f"넣은 횟수 {r['inserted']}" if "inserted" in r else ""), flush=True)
    for key in keys:
        path = HERE / (METHODS[key][0] + ("" if a.cal == "s1k" or key == "5a" else f"_cal{a.cal}") + ".jsonl")   # 5-A 는 --cal 과 무관
        done = {(r["id"], r["seed"]) for r in map(json.loads, path.open())} if path.exists() else set()
        for item, seed in [(i, int(sd)) for sd in a.seeds.split(",") for i in probs]:
            if (item["unique_id"], seed) in done:
                continue
            r = solve(key, item, a.max_new, seed)
            with path.open("a") as fh:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n = {t: r["labels"].count(t) for t in "RET"}
            print(f"방법 {key:2s} {item['unique_id']} 시드{seed} {r['config']} {'정답' if r['correct'] else '오답'} gen={r['gen_len']} {'잘림' if r['truncated'] else '끝까지'} "
                  f"{r['seconds']:.0f}초 평균비트 {r['avg_bits']:.2f} 평균캐시 {r['mean_cache_len']:.0f} 라벨 {n}", flush=True)


if __name__ == "__main__":
    main()
