"""방법 1~4의 값을 기록하고(record), 방법 1~3이 유형을 가르는지 본다(analyze).

  .venv-kvpress/bin/python new-kvpress/run.py record     # 모델을 올려 저장된 풀이 9개를 한 번 통과시키며 방법 1~4를 같이 기록
  .venv-kvpress/bin/python new-kvpress/run.py analyze    # 모델 없이. 방법 폴더마다 result.json 과 fig_auc.png
  .venv-kvpress/bin/python new-kvpress/run.py import-aime                 # 압축 없이 맞힌 AIME 풀이(시드 0)를 solutions_aime/ 로 옮김
  .venv-kvpress/bin/python new-kvpress/run.py record --set aime           # 그 풀이로 기록 → 방법 폴더의 data_aime/
  .venv-kvpress/bin/python new-kvpress/run.py analyze --set aime          # → result_aime.json, fig_auc_aime.png

record 는 이미 기록된 (방법, 문제)는 건너뛴다. 방법을 고르려면 --methods 3_next_token_entropy,4_hidden_probe (어텐션이 필요 없어 빠르다).
방법 4의 분류기 학습은 4_hidden_probe/probe.py, 방법 5는 5_type_words/ 의 method_a.py · method_b.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

HERE = common.HERE
BASE, BASE_CH = "0_baseline_sparsity", "win256_mid@max1"     # 비교 기준: 기존 방법(어텐션 희소도, 확정 캘리브레이션의 정의)
KO = {"TvsE": "전환 대 실행", "RvsE": "추론 대 실행", "TvsR": "전환 대 추론"}


def import_aime():
    """평가에 써 온 AIME 문제 중 압축 없이(fullkv) 맞힌 풀이를 재생용 기록으로 바꾼다. 글만 저장돼 있어 토큰은 다시 나눈다."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(common.MODEL)
    out = HERE / "solutions_aime"
    out.mkdir(exist_ok=True)
    sys.path[:0] = [str(common.ROOT), str(common.ROOT / "thinkv/eval")]
    import run_e4                                           # 3단계 러너의 문제 목록(문제 글)
    probs = {p["unique_id"]: p for p in run_e4.problems()}
    for f in sorted((common.ROOT / "thinkv/result").glob("result_s*/fullkv.jsonl")):
        for r in map(json.loads, f.open()):
            if r["seed"] != 0 or not r["correct"]:
                continue
            q = probs[r["id"]]
            ids = tok(r["output"], add_special_tokens=False, return_tensors="pt").input_ids[0]
            rec = {"idx": r["id"], "problem": q["question"], "instruction": "\nPlease reason step by step.", "token_ids": ids, "input_len": r["input_len"]}
            common.sequence(tok, rec)                       # 프롬프트 길이가 풀 때와 같은지 확인
            torch.save(rec, out / (r["id"].replace("/", "_") + ".pt"))
            print(f"{r['id']}: 풀 때 {r['gen_len']}토큰 → 다시 나눈 {len(ids)}토큰", flush=True)


def record(a):
    ms = [common.method(n) for n in a.methods.split(",")]
    tok, model, _ = common.load_model(attn=any(m.KIND == "attn" for m in ms))
    for f in sorted(a.src.glob("*.pt")):
        todo = [m for m in ms if not (HERE / m.NAME / a.data / f.name).exists()]
        if not todo:
            continue
        r = torch.load(f, weights_only=True)
        t0 = time.time()
        res = common.replay(model, common.sequence(tok, r), int(r["input_len"]), todo, a.chunk)
        for m in todo:
            v = res[m.NAME]
            assert v.shape[common.STEP_DIM[m.KIND]] == len(r["token_ids"]) - 1
            (HERE / m.NAME / a.data).mkdir(exist_ok=True)
            torch.save({"values": v.half(), "channels": m.CHANNELS[:len(v)], "token_ids": r["token_ids"], "input_len": int(r["input_len"]),
                        "idx": r["idx"], "src": f.name}, HERE / m.NAME / a.data / f.name)
        print(f"[{f.stem}] {len(r['token_ids'])} 토큰, {(time.time() - t0) / 60:.1f}분, 기록: {[m.NAME for m in todo]}", flush=True)


def load_values(name, data_dir):
    """→ (채널 이름들, 문제별 (채널, 레이어, 스텝) 배열, 문제별 토큰). 레이어 구분이 없는 값은 레이어 1개로 둔다."""
    ch, vals, ids = [], [], []
    for f in sorted(Path(data_dir).glob("*.pt")):
        r = torch.load(f, weights_only=True)
        ch, v = ([BASE_CH], r["sparsity"][[r["variants"].index(BASE_CH)]]) if name == BASE else (r["channels"], r["values"])
        v = v.float().numpy().astype(np.float64)
        vals.append(v if v.ndim == 3 else v[:, None])
        ids.append(r["token_ids"])
    return ch, vals, ids


def analyze(name, data_dir, out_dir, tok, suffix=""):
    ch, vals, ids = load_values(name, data_dir)
    if not vals:
        print(f"{name}: 기록이 없다 (먼저 record)")
        return None
    labs = [common.keyword_labels(tok, i)[0] for i in ids]
    res = {c: [common.summarize([v[ci, l] for v in vals], labs) for l in range(vals[0].shape[1])] for ci, c in enumerate(ch)}
    for rows in res.values():
        for s in rows:
            s["signal"] = common.verdict(s)
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"result{suffix}.json").write_text(json.dumps(res, indent=1))
    figure(name, res, out_dir / f"fig_auc{suffix}.png")
    print(f"\n== {name} (문제 {len(vals)}개, {sum(v.shape[2] for v in vals):,} 토큰)")
    for c, rows in res.items():
        far = lambda s, p: abs((s[p]["pooled"] or 0.5) - 0.5)
        l, p = max(((l, p) for l in range(len(rows)) for p in common.PAIRS), key=lambda lp: far(rows[lp[0]], lp[1]))
        b = rows[l][p]
        fl = [s["flip_rate"] for s in rows]
        print(f"  {c:16s} 가장 잘 가른 곳: 레이어 {l} {KO[p]} AUC {b['pooled']:.3f} (위치 추세 뺀 뒤 {b['detrended']:.3f}, 문제별 중앙값 {b['per_problem_median']:.3f}) | "
              f"다음 토큰에서 등급이 바뀌는 비율 {min(fl):.2f}~{max(fl):.2f} | 판정 통과 레이어 {[i for i, s in enumerate(rows) if s['signal']]}")
    return res


def figure(name, res, path):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.family"] = ["AppleGothic", "NanumGothic", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(res), 1, figsize=(13, 3.2 * len(res)), squeeze=False)
    for g, (c, rows) in zip(axes[:, 0], res.items()):
        xs = np.arange(len(rows))
        for off, (p, col) in enumerate(zip(common.PAIRS, ["#1baf7a", "#eb6834", "#2a78d6"])):
            y = np.array([s[p]["pooled"] if s[p]["pooled"] is not None else np.nan for s in rows])
            g.bar(xs + (off - 1) * 0.27, y - 0.5, width=0.27, bottom=0.5, color=col, label=KO[p])
            g.plot(xs + (off - 1) * 0.27, [s[p]["detrended"] if s[p]["detrended"] is not None else np.nan for s in rows], "k_", ms=7,
                   label="위치 추세를 뺀 뒤" if off == 0 else None)
        for yv, ls in ((0.5, "-"), (0.65, "--"), (0.35, "--")):
            g.axhline(yv, color="#888", lw=0.8, ls=ls)
        g.set(ylim=(0.1, 0.9), xticks=xs, ylabel="AUC")
        g.set_title(f"{c}: 유형 쌍별 AUC (0.5 = 구분 못 함, 0.5보다 크면 앞 유형에서 값이 더 큼, 점선 = 판정 기준 0.35 / 0.65)", loc="left", fontsize=10)
    axes[0, 0].legend(fontsize=8, ncol=4)
    axes[-1, 0].set_xlabel("레이어")
    fig.suptitle(f"{name} · 키워드 라벨(검증용) 기준", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["record", "analyze", "import-aime"])
    ap.add_argument("--set", default="", choices=["", "aime"], help="비우면 s1K 풀이, aime 면 압축 없이 맞힌 AIME 풀이")
    ap.add_argument("--methods", default=",".join(common.METHODS))
    ap.add_argument("--chunk", type=int, default=512)
    a = ap.parse_args()
    suffix = f"_{a.set}" if a.set else ""
    a.src, a.data = (HERE / "solutions_aime" if a.set else common.SRC), "data" + suffix
    if a.cmd == "import-aime":
        import_aime()
    elif a.cmd == "record":
        record(a)
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(common.MODEL)
        if not a.set:
            analyze(BASE, common.SRC, HERE / BASE, tok)     # 기존 희소도 값은 s1K 풀이에만 저장돼 있다
        for n in common.METHODS[:3]:
            analyze(n, HERE / n / a.data, HERE / n, tok, suffix)
