"""시험 결과 표 (12문제 × 6실행). ✓ 정답·풀이 타당(1점), △ 정답이지만 어거지(0.5점), ▽ 풀이는 타당한데 답을 못 내고 상한에서 끊김(0.5점), ○ 정답·풀이 판정 전, ✗ 오답, 숫자만 있으면 도는 중(지금 토큰)."""
import json, glob, os, re, sys
H = os.path.dirname(os.path.abspath(__file__))
# 2026-12-11 사용자가 OOD 2026/28 · ID 2024/89 를 뺌 (시작 전이라 결과 없음). 12문제.
IDS = "aime2026/2 aime2024/60 aime2026/9 aime2024/67 aime2026/13 aime2024/74 aime2026/14 aime2024/78 aime2026/16 aime2024/85 aime2026/25 aime2024/86".split()
COLS = [(t, m) for t in ("qwen3-1.7b", "qwen3-4b") for m in ("fullkv", "thinkv", "tack")]
# --rerun: 4B 압축을 예산 16,384 로 다시 푼 결과(result_b16384, 2026-12-13)를 예산 3,000 결과·무압축과 나란히. 열 = (모델, 방식[@결과 폴더])
RR = "result_b16384"
if "--rerun" in sys.argv:
    COLS = [("qwen3-1.7b", "fullkv"), ("qwen3-4b", "fullkv"), ("qwen3-4b", "thinkv"), ("qwen3-4b", "tack"), ("qwen3-4b", "thinkv@" + RR), ("qwen3-4b", "tack@" + RR)]
V = json.load(open(f"{H}/audit/verdicts.json")) if os.path.exists(f"{H}/audit/verdicts.json") else {}
# ▽ = 상한에서 끊겨 \\boxed{} 답은 없지만, 타당한 풀이로 정답을 '답'이라 적었고 그 뒤 다른 답으로 바꾸지 않은 실행. 값은 적은 답.
#   사용자 2026-12-13: △(답은 맞고 풀이가 어거지)와 똑같이 0.5점. 정답 수(표준 채점)에는 넣지 않는다.
REACHED = json.load(open(f"{H}/audit/reached.json")) if os.path.exists(f"{H}/audit/reached.json") else {}
cell, score, n = {}, {c: 0 for c in COLS}, {c: [0, 0] for c in COLS}
caps = {c: 0 for c in COLS}      # 상한(32,768토큰)에서 끊긴 실행 수
for t, m in COLS:
    root, m0 = (m.split("@")[1], m.split("@")[0]) if "@" in m else ("result", m)
    for l in open(f"{H}/{root}/{t}/{m0}.jsonl") if os.path.exists(f"{H}/{root}/{t}/{m0}.jsonl") else ():
        r = json.loads(l)
        vk = f"{t}|{m0}|{r['id']}" if root == "result" or r.get("reused") else f"{root}:{t}|{m0}|{r['id']}"   # 그대로 옮긴 실행은 원래 판정을 쓴다
        b = re.findall(r"boxed\{([^}]*)\}", r["output"][-3000:] if not r["correct"] else r["output"])
        v = V.get(vk)
        # 판정 0 = 자동 채점(math_verify)이 틀린 경우: \\boxed{} 답 없이 상한에서 끊겼는데 글 중간에 적힌 값이 맞아 정답으로 찍힌 실행 → 오답으로 센다
        ok = bool(r["correct"]) and v != 0
        mark = "✗" if not ok else {1: "✓", 0.5: "△"}.get(v, "○")
        # 옛 상한(65,536)으로 돈 실행은 32,768 에서 잘라 다시 채점했다: 그 안에 답이 없어 모두 오답·'상한'
        capped = r["truncated"] or r["gen_len"] > 32768
        caps[(t, m)] += bool(capped)
        cell[(r["id"], t, m)] = f"{mark} {b[-1] if b and not (capped and not ok) else ''} {'상한' if capped else '%.1fk' % (r['gen_len'] / 1000)}".replace("  ", " ")
        n[(t, m)][0] += 1; n[(t, m)][1] += ok; score[(t, m)] += (v or 1) if ok else 0
        if not ok and vk in REACHED:
            cell[(r["id"], t, m)] = f"▽ {REACHED[vk]} {'상한' if capped else '%.1fk' % (r['gen_len'] / 1000)}"; score[(t, m)] += 0.5
    for f in glob.glob(f"{H}/{root}/{t}/.busy_{m0}_*"):
        i = os.path.basename(f)[len(f".busy_{m0}_"):].replace("_", "/")
        p = re.findall(r"\[진행\] (\d+)토큰", open(f"{H}/{root}/{t}/log_{m0}_{i.replace('/', '_')}.txt").read())
        cell.setdefault((i, t, m), f"{int(p[-1]) / 1000:.1f}k…" if p else "시작")
name = {"fullkv": "무압축", "thinkv": "ThinKV", "tack": "TACK", "thinkv@" + RR: "ThinKV 16.4k", "tack@" + RR: "TACK 16.4k"}
print("| 문제 | " + " | ".join(f"{t[6:].upper()} {name[m]}" for t, m in COLS) + " |\n|" + "---|" * (len(COLS) + 1))
for i in IDS:
    print(f"| {i[4:]} {'OOD' if '2026' in i else 'ID'} | " + " | ".join(cell.get((i, t, m), "·") for t, m in COLS) + " |")
print("| **정답/끝남** | " + " | ".join(f"{n[c][1]}/{n[c][0]}" for c in COLS) + " |")
print("| **점수** | " + " | ".join(f"{score[c]:g}" for c in COLS) + " |")
print("| **상한에서 끊김** | " + " | ".join(f"{caps[c]}/{n[c][0]}" for c in COLS) + " |")

if "--mem" in sys.argv and "--rerun" not in sys.argv:   # 모델 크기(가중치)와 견준 실제 메모리. python3 slm-comparison/table.py --mem
    # 가중치 = 모델 폴더의 safetensors 파일 크기 합 (bf16, 임베딩 포함). 실행도 bf16 으로 올린다
    W = {"qwen3-1.7b": 3441185608 + 622329984, "qwen3-4b": 3957900840 + 3987450520 + 99630640}
    med = lambda v: sorted(v)[len(v) // 2] if len(v) % 2 else sum(sorted(v)[len(v) // 2 - 1:len(v) // 2 + 1]) / 2
    print("\n| 실행 | 가중치 | 실제 KV 중앙값 | 실제 KV 최대 | 프로세스 최대 메모리 중앙값 | 프로세스 최대 메모리 최대 |\n|" + "---|" * 6)
    for t, m in COLS:
        R = [json.loads(l) for l in open(f"{H}/result/{t}/{m}.jsonl")]
        kv = [r.get("kv_bytes_live") or r["kv_bytes_fullkv"] for r in R]
        fp = [r["footprint_peak_bytes"] for r in R]   # macOS 가 센 그 프로세스의 최대 메모리 (가중치 + KV + 실행 환경)
        w = W[t]
        print(f"| {t[6:].upper()} {name[m]} | {w / 1e9:.2f}GB | {med(kv) / 1e9:.2f}GB ({100 * med(kv) / w:.0f}%) | {max(kv) / 1e9:.2f}GB ({100 * max(kv) / w:.0f}%)"
              f" | {med(fp) / 1e9:.1f}GB ({med(fp) / w:.1f}배) | {max(fp) / 1e9:.1f}GB ({max(fp) / w:.1f}배) |")
