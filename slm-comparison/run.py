"""5단계: AIME 2026 10문제를 세 방식으로 푼다. 압축 방식은 실제 2·4비트 저장이다 (가짜 양자화로는 돌리지 않는다).
(2026-12-08 사용자: "논문ThinKV 방식 그대로 가져간거랑 이웃방식 무압축, 이렇게 3개만", 예산 3,000, 상한 65,536)

  fullkv  무압축. 512토큰마다 진행 줄
  thinkv  논문 ThinKV: 128토큰 구간, 구간마다 측정 층 L* 의 희소도 평균 하나로 R/E/T, 보존 64 → 32 → 16 → 8 → 4,
          추론·실행 4비트·전환 2비트, K-평균으로 남길 토큰 고르기. 엔진은 8B 의 real_combo (층 판정만 평균으로 바꾼다)
  tack    TACK (Thought-Aware Chunk Keeping, 예전 이름 "이웃 조각"): 8B 와 같은 규칙 (토큰마다 층 묶음별 라벨, 유형별 버퍼, 마지막 층은 투표, 전환 때 4토큰까지·예산을 넘으면 0까지,
          연속한 4토큰 조각을 어텐션 점수로 통째로). 엔진은 8B 의 real_buffer
  층·문턱은 config.json (4단계에서 사람이 확정).

  python slm-comparison/run.py --method tack --ids aime2026/2,aime2024/60 [--max-new 65536] [--budget 3000]
  python slm-comparison/run.py --check [--device mps]       작은 무작위 Qwen3 로 세 방식의 실행 길을 끝까지 (모델을 내려받지 않는다)
결과: result/{method}.jsonl (한 문제 한 줄, 생성 글·정오·토큰당 시간·실제 KV 바이트·프로세스 메모리 포함)
Mac: 모델은 GPU(mps), KV 저장·어텐션은 CPU. GPU 서버(cuda): 모델·KV 모두 GPU, 어텐션은 Triton (TACK 의 '봤는지' 행은 아직 느린 예비 길).
"""
import argparse
import json
import os
import sys
import time
from dataclasses import fields

import common  # noqa: F401
import torch
from transformers import AttentionInterface

from common import EVAL_IDS, MODEL, RESULT_DIR, device, problems, load_config, mask_off, model_shape

import run_calib as rc        # 8B 쪽 (고치지 않는다): COMBOS·classify·combine·make_press·log_summary
import run_e4
import real_combo
from real_buffer import footprint_peak

REF = {"max1": "max", "top5": "top5"}
CHUNK = "slm17_strong_perlayer_each_decoding_buffer8_vote31_freq_chunk4"   # 이름 끝으로 8B 쪽이 '31번 층 투표 + 이웃 조각'을 고른다
PROG = {"n": 0, "t0": 0.0, "last": 0.0}


class MeanEngine(real_combo.ComboEngine):
    """논문 ThinKV: 구간 라벨 = 측정 층 L* 희소도의 평균을 문턱과 견준 것. 측정 층은 층 순서대로 재이므로 가장 깊은 층(spec 의 하나뿐인 키)에서 평균을 낸다."""
    mean_layers = ()

    def measure(self, l, q, scaling):
        v = super().measure(l, q, scaling)
        if not self.mean_layers:
            return v
        self._acc = getattr(self, "_acc", {})
        self._acc[l] = v
        if l != max(self.mean_layers):
            return v
        xs = [self._acc[L] for L in self.mean_layers if self._acc.get(L) == self._acc.get(L)]    # NaN 은 뺀다
        return sum(xs) / len(xs) if xs else float("nan")


real_combo.ComboEngine = MeanEngine     # RealCombo.__call__ 이 이 이름으로 엔진을 만든다 (이 프로세스 안에서만)


def thinkv_press(cfg, max_new, budget, seed):
    t = cfg["thinkv"]
    th = tuple(t["theta"])
    # 층마다 희소도 종류가 다를 수 있다 (2026-12-09 사용자: 1.7B 는 표 맨 위 네 줄 = 512칸 상위5·512칸 최댓값·256칸 상위5 섞임).
    # "keys" 가 없으면 예전처럼 모든 층이 "key" 하나.
    kind = dict(zip(t["layers"], t.get("keys") or [t["key"]] * len(t["layers"])))
    fn = {int(L): (REF[k.split("_")[1]], int(k[1:4])) for L, k in kind.items()}
    Ls = sorted(fn)
    top = max(Ls)
    combo = (top, fn[top][0], th, [(L, fn[L][0], th, fn[L][1]) for L in Ls if L != top])
    rb = real_combo.RealCombo(max_new, combo, rc.classify, rc.combine, budget, (64, 32, 16, 8, 4), tau=128, seed=seed)
    rb.spec = {top: th}                                     # 판정은 평균 하나 (가장 깊은 층 자리에 둔다)
    rb.fns = fn                                             # 엔진은 __call__ 에서 이 값으로 만든다 (가장 깊은 층의 창도 여기서)
    MeanEngine.mean_layers = tuple(Ls)
    return rb


def tack_press(cfg, max_new, budget, seed):
    c = cfg["tack"]
    L0, ref0, th0 = c["main"]
    rc.COMBOS[CHUNK] = (int(L0), REF[ref0], tuple(th0), [(int(L), REF[r], tuple(th), int(w)) for L, r, th, w in c["extras"]])
    rc.BUFFER.add(CHUNK)
    run_e4.SETTINGS[CHUNK] = dict(run_e4.SETTINGS["thinkv"], layer=int(L0), theta=tuple(th0))
    # 2026-12-08 사용자: 바닥 4 → 8, 8 아래는 1씩 (8B 의 --t-floor 4, …8,6,4,2,1,0 에서 바꿈). 점수·흐려짐은 8B 와 같다
    rc.STATE.update(tfloor=8, score="rate", fade=0.8)
    return rc.make_press(CHUNK, seed, budget, (91, 64, 45, 32, 23, 16, 11, 8, 7, 6, 5, 4, 3, 2, 1, 0), max_new)


def attn_progress(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    """무압축: 512토큰마다 진행 줄. 계산은 eager 그대로다."""
    from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward
    if module.layer_idx == 0:
        now = time.perf_counter()
        if query.shape[2] > 1:
            PROG.update(n=0, t0=now, last=now)
        else:
            PROG["n"] += 1
            if PROG["n"] % 512 == 0:
                print(f"[진행] {PROG['n']}토큰 | 최근 512토큰: 토큰당 {(now - PROG['last']) / 512 * 1e3:.0f}ms | 캐시 {key.shape[2]} | "
                      f"시작 후 {(now - PROG['t0']) / 60:.1f}분 | {time.strftime('%H:%M')}", flush=True)
                PROG["last"] = now
    return eager_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout)


def make(method, cfg, max_new, budget, seed):
    if method == "fullkv":
        return None
    return thinkv_press(cfg, max_new, budget, seed) if method == "thinkv" else tack_press(cfg, max_new, budget, seed)


def solve(item, method, cfg, tok, model, dev, max_new, budget, seed):
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    p = make(method, cfg, max_new, budget, seed)
    r = run_e4.baseline(item, tok, model, dev, max_new, seed, press=p, press_name=method)
    r.update(method=method, model=MODEL, split=item.get("split"), budget=None if p is None else budget, correct=bool(r["correct"]))
    if p is not None:
        r.update(**rc.log_summary(p))
        r.update(real4=True, **p.stats())
    else:
        _, _, _, tok_kv = model_shape(model.config)
        r.update(tpot_ms={"mean": 1e3 * r["seconds"] / max(r["gen_len"], 1)}, kv_bytes_fullkv=(r["input_len"] + r["gen_len"]) * tok_kv,
                 footprint_peak_bytes=footprint_peak())
    if dev == "cuda":
        r["cuda_peak_bytes"] = torch.cuda.max_memory_allocated()
    return json.loads(json.dumps(r, default=str))


def load(dev, model_name=MODEL, cfg_obj=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AttentionInterface.register("slm_fullkv", attn_progress)
    if dev == "mps":
        mask_off()
    tok = AutoTokenizer.from_pretrained(model_name)
    if cfg_obj is not None:                                  # 검사용 작은 무작위 모델
        from transformers import Qwen3ForCausalLM
        torch.manual_seed(0)
        model = Qwen3ForCausalLM(cfg_obj).to(torch.bfloat16).to(dev).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map=dev)
    model.set_attn_implementation("slm_fullkv")              # 압축 방식은 press 가 실행 동안 자기 어텐션으로 바꿨다가 되돌린다
    return tok, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=("fullkv", "thinkv", "tack"))
    ap.add_argument("--ids", default=",".join(EVAL_IDS))      # aime2026/2,aime2024/60 꼴
    ap.add_argument("--max-new", type=int, default=65536)
    ap.add_argument("--budget", type=int, default=3000)     # 0 = 퇴출 없음: 전환 규칙·예산 규칙을 둘 다 끄고 실제 2·4비트 저장만 (엔진의 budget=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(RESULT_DIR))
    a = ap.parse_args()
    cfg = load_config() if a.method != "fullkv" else {}
    dev = device()
    if dev == "mps":
        run_e4.get_device = lambda: "mps"
    out = os.path.join(a.out, f"{a.method}.jsonl")
    os.makedirs(a.out, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    items = [p for p in problems() if p["unique_id"] in a.ids.split(",") and p["unique_id"] not in done]
    if not items:
        print("할 것 없음"); return
    tok, model = load(dev)
    for item in items:
        r = solve(item, a.method, cfg, tok, model, dev, a.max_new, a.budget or None, a.seed)
        with open(out, "a") as fh:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{a.method} {item['unique_id']} ok={r['correct']} gen={r['gen_len']} cache={r.get('cache_len')} {r['seconds']:.0f}s", flush=True)


def check(dev="cpu", n=400):
    """작은 무작위 Qwen3(진짜 모델과 같은 층 수·KV 헤드 수, 폭만 작게)로 세 방식의 실행 길을 끝까지. 진짜 1.7B 는 올리지 않는다."""
    from transformers import AutoConfig
    real = AutoConfig.from_pretrained(MODEL)
    small = AutoConfig.from_pretrained(MODEL)
    small.update(dict(hidden_size=256, intermediate_size=512, num_attention_heads=16, num_key_value_heads=8, head_dim=64))   # 헤드 차원은 64의 배수여야 한다 (C++ 커널. 진짜는 128)
    nL = real.num_hidden_layers
    assert (small.num_hidden_layers, small.num_key_value_heads) == (nL, real.num_key_value_heads)
    tok, model = load(dev, cfg_obj=small)
    for m in model.modules():
        if hasattr(m, "q_proj"):
            m.q_proj.weight.data *= 30                       # 어텐션이 고르게 퍼지지 않게 (유형이 섞이게)
    T4 = [7, 13, 20, nL - 1]                                  # 검사용 층 (진짜 층은 캘리브레이션이 정한다)
    cfg = {"thinkv": {"layers": T4, "key": "w256_max1", "theta": [0.30, 0.45]},
           "tack": {"main": [18, "top5", [0.30, 0.43]],
                      "extras": [[3, "top5", [0.34, 0.48], 512], [9, "max1", [0.30, 0.46], 256], [13, "top5", [0.36, 0.49], 256],
                                 [14, "top5", [0.38, 0.49], 256], [19, "top5", [0.36, 0.55], 512], [24, "max1", [0.49, 0.67], 512],
                                 [nL - 1, "max1", [0.25, 0.47], 256]]}}
    item = {"unique_id": "tiny/0", "answer": "1", "question": "What is 1 + 0?"}
    plen = len(tok(tok.apply_chat_template([{"role": "user", "content": item["question"] + "\nPlease reason step by step."}], tokenize=False, add_generation_prompt=True)).input_ids)
    budget = plen + 200
    for method in ("fullkv", "thinkv", "tack"):
        p = make(method, cfg, n, budget, 0)
        if method == "thinkv":                               # 128토큰 구간이면 400토큰에 구간이 셋뿐이라 작게 (전환·퇴출이 일어나게)
            p.tau, p.retain = 32, (16, 8, 4)
        if method == "tack":
            p.p.tau = 32
        r = run_e4.baseline(item, tok, model, dev, n, 0, press=p, press_name=method)
        if p is not None:
            r.update(**rc.log_summary(p))
            r.update(p.stats())
        r = json.loads(json.dumps(r, default=str))
        assert r["gen_len"] == n, r["gen_len"]
        if p is None:
            print(f"check ok: 작은 무작위 {MODEL} 꼴 ({nL}층, {dev}) 무압축 {n}토큰, 캐시 {r['cache_len']}")
            continue
        assert r["kv_bytes_live"] < r["kv_bytes_fullkv_same_len"] and r["kv_device"] in ("cpu", "cuda", "cuda:0")
        if method == "thinkv":
            E = p.engine
            assert set(E._acc) == set(T4) and set(E.spec) == {nL - 1} and set(E.fns) == set(T4), "네 층을 재고 판정은 평균 하나"
            vals = [E._acc[L] for L in T4 if E._acc[L] == E._acc[L]]
            assert abs(E.vals[nL - 1] - sum(vals) / len(vals)) < 1e-9, "가장 깊은 층 자리의 값 = 네 층 평균"
            assert len(r["labels_each"]) == len(r["labels"]) - 1 and all(len(x) == 1 for x in r["labels_each"]), "판정은 평균 하나"
            assert max(p.last_log["cache_len"]) <= budget + 1e-6
            extra = f"유형 {r['labels']}, K-평균 {r['kmeans']['calls']}번"
        else:
            assert r["select"] == "freq_chunk4" and r["label31"] == "vote" and r["t_floor"] == 8
            extra = f"층 묶음 {len(r['band_layers'])}개, 끝 캐시 {min(r['cache_len_bands'].values())} ~ {max(r['cache_len_bands'].values())}"
        print(f"check ok: 작은 무작위 Qwen3 ({dev}) {method} {n}토큰, 예산 {budget}, 끝 캐시 {r['cache_len']}, "
              f"실제 KV 가 무압축의 {r['kv_bytes_live'] / r['kv_bytes_fullkv_same_len']:.0%}, 토큰당 {r['tpot_ms']['mean']:.0f}ms | {extra}")
    for method in ("thinkv", "tack"):                        # --budget 0: 퇴출이 한 번도 없고(캐시 = 프롬프트 + 생성), 저장은 여전히 실제 2·4비트
        p = make(method, cfg, n, None, 0)
        r = run_e4.baseline(item, tok, model, dev, n, 0, press=p, press_name=method)
        r.update(**rc.log_summary(p))
        r.update(p.stats())
        assert r["n_evictions"] == 0 and r["cache_len"] >= plen + n - 2 and r["kv_bytes_live"] < 0.5 * r["kv_bytes_fullkv_same_len"], (method, r["cache_len"], plen + n)
        print(f"check ok: {method} 퇴출 없음, 끝 캐시 {r['cache_len']} (프롬프트 {plen} + {n}), 실제 KV 가 무압축의 {r['kv_bytes_live'] / r['kv_bytes_fullkv_same_len']:.0%}, 평균 비트 {r['avg_bits']:.2f}")


if __name__ == "__main__":
    if "--check" in sys.argv:
        d = next((sys.argv[i + 1] for i, x in enumerate(sys.argv[:-1]) if x == "--device"), "cpu")
        if d == "mps":
            run_e4.get_device = lambda: "mps"
        check(d)
    else:
        main()
