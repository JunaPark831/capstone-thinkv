"""방법 4 변형 · 정답 라벨을 키워드 대신 '무압축 풀이에서 잰 희소도'로 만든 분류기 (2026-12-04 사용자 제안).
토큰의 은닉 벡터 → 선형 또는 작은 MLP → 그 스텝의 희소도가 정한 유형(실행/추론/전환). 학습 코드는 probe.py 것을 그대로 쓴다.
점수는 문제 하나를 통째로 빼고 나머지로 학습한 뒤 그 문제에서 잰 '유형별로 맞힌 비율의 평균'(찍으면 1/3).
at_block_edge 는 압축이 실제로 판정하는 자리(128스텝 구간의 마지막 스텝)에서만 잰 같은 점수, agree_at_block_edge 는 그 자리에서 라벨이 같은 비율.

사용: .venv-kvpress/bin/python new-kvpress/4_hidden_probe/probe_sparsity.py [--set aime]
  은닉 벡터: data/ (s1K) 또는 data_aime/.  희소도: s1K 는 new-eviction-method/sparsity-ref/phi/, AIME 는 0_baseline_sparsity/data_aime/ (collect_aime.py)
결과: result_sparsity.json 또는 result_sparsity_aime.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402

TAU = 128
# 이름: [(기준, 층, (문턱 1, 문턱 2)), ...]. 값은 new-eviction-method/sparsity-ref/run_calib.py 의 설정과 같다(최근 256칸 창을 쓰는 것만).
CALS = {
    "thinkv_24": [("max1", 24, (0.2955, 0.4932))],                                       # 기존: 최댓값 기준, 24번 층
    "thinkv_new_7": [("top5", 7, (0.339, 0.443))],                                       # 새 캘리브레이션: 상위 5개 평균 기준, 7번 층
    "thinkv_max_30_top5_7": [("top5", 7, (0.339, 0.443)), ("max1", 30, (0.2549, 0.4685))],   # 두 층 투표
}


def vote(labs):
    """labs (층, 스텝) → 스텝별 최다 득표 라벨. 동률이면 실행=전환은 실행, 그 밖은 추론 (run_calib.combine 과 같은 규칙)."""
    n = np.stack([(labs == k).sum(0) for k in range(3)])
    top = n == n.max(0)
    return np.where(top.sum(0) == 1, top.argmax(0), np.where(top[0] & top[2] & ~top[1], 0, 1))


def sparsity_labels(phi, cal):
    """phi {"max1" | "top5": (층, 스텝)}, cal [(기준, 층, 문턱), ...] → 스텝별 라벨 (0 실행, 1 추론, 2 전환, 희소도가 없는 스텝은 -1)."""
    vs = np.stack([phi[ref][L] for ref, L, _ in cal])
    labs = np.stack([np.digitize(v, th) for v, (_, _, th) in zip(vs, cal)])            # 문턱 1 미만 0, 사이 1, 문턱 2 이상 2
    return np.where(np.isnan(vs).any(0), -1, vote(labs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="", choices=["", "aime"])
    a = ap.parse_args()
    tag = f"_{a.set}" if a.set else ""
    probe = common.load_py(HERE / "probe.py")
    phi_dir = HERE.parent / "0_baseline_sparsity/data_aime" if a.set else common.ROOT / "new-eviction-method/sparsity-ref/phi"
    files = [f for f in sorted((HERE / f"data{tag}").glob("*.pt")) if (phi_dir / f"{f.stem}.npz").exists()]
    assert len(files) >= 2, f"은닉 벡터와 희소도가 둘 다 있는 문제가 2개 이상 있어야 한다 ({phi_dir})"
    recs = [torch.load(f, weights_only=True, mmap=True) for f in files]
    phis = [dict(np.load(phi_dir / f"{f.stem}.npz")) for f in files]
    assert all(p["max1"].shape[1] == r["values"].shape[1] for p, r in zip(phis, recs)), "희소도와 은닉 벡터의 스텝 수가 다르다"
    print(f"문제 {len(files)}개: {[f.stem for f in files]}", flush=True)
    res = {}
    for cname, cal in CALS.items():
        labs = [sparsity_labels(p, cal) for p in phis]
        keep = [l >= 0 for l in labs]
        ys = [l[k] for l, k in zip(labs, keep)]
        y = np.concatenate(ys)
        edge = np.concatenate([(np.arange(len(l)) % TAU == TAU - 1)[k] for l, k in zip(labs, keep)])
        share = lambda v: [round(float(x), 3) for x in np.bincount(v, minlength=3) / len(v)]     # 실행, 추론, 전환
        res[cname] = {"label_share_E_R_T": share(y), "label_share_at_block_edge": share(y[edge]), "n_tokens": len(y), "n_block_edges": int(edge.sum())}
        print(f"\n== {cname}: 토큰 {len(y):,}개, 정답 비율 실행/추론/전환 {share(y)}, 구간 경계 {int(edge.sum())}곳 {share(y[edge])}", flush=True)
        for li, name in enumerate(recs[0]["channels"]):
            Xs = [r["values"][li][torch.as_tensor(k)].numpy() for r, k in zip(recs, keep)]
            for kind in ("linear", "mlp"):
                preds = probe.leave_one_out(Xs, ys, kind == "mlp")
                pred = np.concatenate(preds)
                res[cname].setdefault(name, {})[kind] = s = {
                    "balanced_acc": probe.balanced_acc(pred, y), "at_block_edge": probe.balanced_acc(pred[edge], y[edge]),
                    "agree_at_block_edge": float((pred[edge] == y[edge]).mean()), "pred_share_at_block_edge": share(pred[edge]),
                    "per_problem": [probe.balanced_acc(p, t) for p, t in zip(preds, ys)]}
                print(f"  {name:4s} {kind:6s} 뺀 문제에서 {s['balanced_acc']:.3f} | 구간 경계에서 {s['at_block_edge']:.3f}, 같은 라벨 {s['agree_at_block_edge']:.2f}, "
                      f"예측 비율 {s['pred_share_at_block_edge']}", flush=True)
        (HERE / f"result_sparsity{tag}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
