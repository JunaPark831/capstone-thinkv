"""방법 4 · 은닉 상태 탐침(학습 부분): 토큰의 은닉 벡터 → 선형 또는 작은 MLP → 실행/추론/전환.
정답은 키워드 라벨(논문 표 7)에서 시작한다. 점수는 문제 하나를 통째로 빼고 나머지로 학습한 뒤 그 문제에서 잰
'유형별로 맞힌 비율의 평균'(찍으면 1/3). 키워드에서 떨어진 거리별 점수와 h0(임베딩, 문맥을 못 봄)은 누수 확인용이다.

사용: .venv-kvpress/bin/python new-kvpress/4_hidden_probe/probe.py [--set aime] [--exclude aime2024_64]     (먼저 run.py record 로 data/ 가 있어야 한다)
결과: result.json (레이어·분류기별 점수), probe.pt (가장 잘 맞힌 분류기를 9문제 전부로 다시 학습한 것, 방법 5-B 가 쓴다)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402


def build(d, mlp):
    return nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 3)) if mlp else nn.Linear(d, 3)


def fit(X, y, mlp, steps=600, seed=0):
    torch.manual_seed(seed)
    X, y = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    net = build(X.shape[1], mlp)
    w = len(y) / (3 * torch.bincount(y, minlength=3).clamp_min(1).float())     # 드문 유형(실행)이 묻히지 않게 가중
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    for _ in range(steps):
        i = torch.randint(len(y), (1024,))
        loss = nn.functional.cross_entropy(net((X[i] - mu) / sd), y[i], weight=w)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {"net": net.eval(), "mu": mu, "sd": sd}


def predict(p, X):
    with torch.no_grad():
        return p["net"]((torch.as_tensor(X, dtype=torch.float32) - p["mu"]) / p["sd"]).argmax(-1).numpy()


def leave_one_out(Xs, ys, mlp):
    """문제 하나를 빼고 나머지로 학습 → 뺀 문제에 대한 예측. 문제 순서대로 예측 배열 목록."""
    return [predict(fit(np.concatenate(Xs[:i] + Xs[i + 1:]), np.concatenate(ys[:i] + ys[i + 1:]), mlp), Xs[i]) for i in range(len(Xs))]


def balanced_acc(pred, y):
    """유형별로 맞힌 비율의 평균. 많은 유형만 찍어서는 1/3을 못 넘는다."""
    return float(np.mean([(pred[y == k] == k).mean() for k in range(3) if (y == k).any()]))


def load(path):
    """저장한 분류기 → (은닉 상태 레이어 번호, predict 에 넣을 분류기)"""
    s = torch.load(path, weights_only=True)
    net = build(len(s["mu"]), s["mlp"])
    net.load_state_dict(s["state"])
    return s["layer"], {"net": net.eval(), "mu": s["mu"], "sd": s["sd"]}


def main():
    from transformers import AutoTokenizer
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="", choices=["", "aime"], help="aime = run.py record --set aime 로 기록한 AIME 풀이")
    ap.add_argument("--exclude", default=None, help="저장할 분류기를 학습할 때 뺄 문제 파일 이름(예: aime2024_64). 그 문제를 풀 때 쓰려고")
    a = ap.parse_args()
    tag = f"_{a.set}" if a.set else ""
    tok = AutoTokenizer.from_pretrained(common.MODEL)
    files = sorted((HERE / f"data{tag}").glob("*.pt"))
    recs = [torch.load(f, weights_only=True, mmap=True) for f in files]
    assert recs, "은닉 벡터가 없다. 먼저 new-kvpress/run.py record"
    lab_dist = [common.keyword_labels(tok, r["token_ids"]) for r in recs]
    keep = [lab >= 0 for lab, _ in lab_dist]                                   # 키워드 라벨이 붙은 토큰만 쓴다
    ys = [lab[k] for (lab, _), k in zip(lab_dist, keep)]
    y, dist = np.concatenate(ys), np.concatenate([d[k] for (_, d), k in zip(lab_dist, keep)])

    def features(li):
        return [r["values"][li][torch.as_tensor(k)].numpy() for r, k in zip(recs, keep)]

    res, best = {}, (0.0, None)
    for li, name in enumerate(recs[0]["channels"]):
        Xs = features(li)
        res[name] = {}
        for kind in ("linear", "mlp"):
            preds = leave_one_out(Xs, ys, kind == "mlp")
            pred = np.concatenate(preds)
            acc = balanced_acc(pred, y)
            res[name][kind] = {"balanced_acc": acc, "per_problem": [balanced_acc(p, t) for p, t in zip(preds, ys)],
                               "by_distance": {f"{a}-{b - 1}": balanced_acc(pred[(dist >= a) & (dist < b)], y[(dist >= a) & (dist < b)])
                                               for a, b in ((0, 8), (8, 32), (32, 64))}}
            print(f"{name:4s} {kind:6s} 뺀 문제에서 {acc:.3f} (찍으면 0.333) | 키워드에서 떨어진 거리별 {res[name][kind]['by_distance']}", flush=True)
            if name != "h0" and acc > best[0]:
                best = (acc, (li, name, kind))
    (HERE / f"result{tag}.json").write_text(json.dumps(res, indent=1))
    acc, (li, name, kind) = best
    use = [i for i, f in enumerate(files) if f.stem != a.exclude]
    Xs = features(li)
    p = fit(np.concatenate([Xs[i] for i in use]), np.concatenate([ys[i] for i in use]), kind == "mlp")
    torch.save({"layer": int(name[1:]), "mlp": kind == "mlp", "state": p["net"].state_dict(), "mu": p["mu"], "sd": p["sd"],
                "held_out_balanced_acc": acc, "trained_on": [files[i].stem for i in use]}, HERE / f"probe{tag}.pt")
    print(f"저장: probe{tag}.pt ({name}, {kind}, 뺀 문제 점수 {acc:.3f}, 학습에 쓴 문제 {len(use)}개)")


if __name__ == "__main__":
    main()
