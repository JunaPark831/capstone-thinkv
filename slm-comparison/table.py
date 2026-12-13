"""시험 결과 표 (12문제 × 6실행). ✓ 정답·풀이 타당(1점), △ 정답이지만 어거지(0.5점), ○ 정답·풀이 판정 전, ✗ 오답, 숫자만 있으면 도는 중(지금 토큰)."""
import json, glob, os, re
H = os.path.dirname(os.path.abspath(__file__))
# 2026-12-11 사용자가 OOD 2026/28 · ID 2024/89 를 뺌 (시작 전이라 결과 없음). 12문제.
IDS = "aime2026/2 aime2024/60 aime2026/9 aime2024/67 aime2026/13 aime2024/74 aime2026/14 aime2024/78 aime2026/16 aime2024/85 aime2026/25 aime2024/86".split()
COLS = [(t, m) for t in ("qwen3-1.7b", "qwen3-4b") for m in ("fullkv", "thinkv", "tack")]
V = json.load(open(f"{H}/audit/verdicts.json")) if os.path.exists(f"{H}/audit/verdicts.json") else {}
cell, score, n = {}, {c: 0 for c in COLS}, {c: [0, 0] for c in COLS}
for t, m in COLS:
    for l in open(f"{H}/result/{t}/{m}.jsonl") if os.path.exists(f"{H}/result/{t}/{m}.jsonl") else ():
        r = json.loads(l)
        b = re.findall(r"boxed\{([^}]*)\}", r["output"][-3000:] if not r["correct"] else r["output"])
        v = V.get(f"{t}|{m}|{r['id']}")
        # 판정 0 = 자동 채점(math_verify)이 틀린 경우: \\boxed{} 답 없이 상한에서 끊겼는데 글 중간에 적힌 값이 맞아 정답으로 찍힌 실행 → 오답으로 센다
        ok = bool(r["correct"]) and v != 0
        mark = "✗" if not ok else {1: "✓", 0.5: "△"}.get(v, "○")
        # 옛 상한(65,536)으로 돈 실행은 32,768 에서 잘라 다시 채점했다: 그 안에 답이 없어 모두 오답·'상한'
        capped = r["truncated"] or r["gen_len"] > 32768
        cell[(r["id"], t, m)] = f"{mark} {b[-1] if b and not (capped and not ok) else ''} {'상한' if capped else '%.1fk' % (r['gen_len'] / 1000)}".replace("  ", " ")
        n[(t, m)][0] += 1; n[(t, m)][1] += ok; score[(t, m)] += (v or 1) if ok else 0
    for f in glob.glob(f"{H}/result/{t}/.busy_{m}_*"):
        i = os.path.basename(f)[len(f".busy_{m}_"):].replace("_", "/")
        p = re.findall(r"\[진행\] (\d+)토큰", open(f"{H}/result/{t}/log_{m}_{i.replace('/', '_')}.txt").read())
        cell.setdefault((i, t, m), f"{int(p[-1]) / 1000:.1f}k…" if p else "시작")
name = {"fullkv": "무압축", "thinkv": "ThinKV", "tack": "TACK"}
print("| 문제 | " + " | ".join(f"{t[6:].upper()} {name[m]}" for t, m in COLS) + " |\n|" + "---|" * 7)
for i in IDS:
    print(f"| {i[4:]} {'OOD' if '2026' in i else 'ID'} | " + " | ".join(cell.get((i, t, m), "·") for t, m in COLS) + " |")
print("| **정답/끝남** | " + " | ".join(f"{n[c][1]}/{n[c][0]}" for c in COLS) + " |")
print("| **점수** | " + " | ".join(f"{score[c]:g}" for c in COLS) + " |")
