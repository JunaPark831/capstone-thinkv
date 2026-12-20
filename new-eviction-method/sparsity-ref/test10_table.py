"""새 10문제 표: 무압축 · 8층 투표 · 2층 판정 · 이웃 조각. 칸 = 판정 생성 토큰 / 평균 캐시 / 걸린 시간(분). 도는 실행은 지금 토큰 / 지금까지 평균 캐시(기록이 남는 방식만)."""
import json, glob, os, re, subprocess
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_test10"))   # 사용: python3 new-eviction-method/sparsity-ref/test10_table.py
B = "thinkv_strong_perlayer_each_decoding_buffer8_vote31_freq_chunk4"
cols = [("무압축", "fullkv", "fullkv"), ("8층 투표", "thinkv_vote8", "vote8"), ("2층 판정", "thinkv_max_30_top5_7", "two"), ("TACK", B, "chunk4")]
res = {}
for _, setting, _ in cols:
    if os.path.exists(setting + ".jsonl"):
        for l in open(setting + ".jsonl"):
            r = json.loads(l); res[(setting, r["id"])] = r
ps = subprocess.run("ps -axo etime,command | grep -E '(run_calib|vote_variants).py --settings' | grep -v grep | grep 'bin/python' | grep -v caffeinate", shell=True, capture_output=True, text=True).stdout
run, fakerun = {}, set()
FAKE = ""            # 사용자 2026-12-07: "가짜 양자화 여부는 안알려줘도 돼" → 표에 표시하지 않는다. 예전 값: " (가짜 양자화)"                           # 8층 투표·2층 판정에서 실제 2·4비트 저장이 아닌 실행 (2026-12-06 23:45 전에 띄운 것)
for line in ps.splitlines():
    m = re.search(r"^\s*(\S+) .*--settings (\S+) .*--ids (\S+) --out \S*run_test10", line)
    if m: run[(m[2], m[3])] = m[1]; fakerun |= {(m[2], m[3])} if "run_calib.py" in line else set()
ids = ["aime2024/82", "aime2024/83", "aime2024/84", "aime2024/87", "aime2025/1", "aime2025/4", "aime2025/6", "aime2025/8", "aime2025/9", "aime2025/11"]     # 2026-12-07: 88번을 빼고 2025년 11번을 넣었다 (사용자 지시)
VERD = json.load(open("verdicts.json"))    # "방식|문제" -> 1(타당) 또는 0.5(어거지)
def mark(short, i, r):
    if not r["correct"]: return "✗"
    v = VERD.get(f"{short}|{i}")
    return {1: "✓", 0.5: "△"}.get(v, "정답(판정 전)")
DER = json.load(open("derived.json")) if os.path.exists("derived.json") else {}     # 다시 돌리지 않고 진행 기록으로 정한 결과 ("방식|문제")
def cell(setting, short, i):
    r = res.get((setting, i))
    d = DER.get(f"{short}|{i}")
    if not r and d: return f"✗ {d['gen_len']:,} (잘림) / {d['mean_cache_len']:,} / {d['minutes']}분"
    if r:
        c = f" / {round(r['mean_cache_len']):,}" if r.get("mean_cache_len") else ""
        return f"{mark(short, i, r)} {r['gen_len']:,}{' (잘림)' if r['truncated'] else ''}{c} / {round(r['seconds'] / 60)}분{FAKE if short in ('vote8', 'two') and not r.get('real4') else ''}"
    if (setting, i) in run:                     # 도는 실행: 시작 시각이 아니라 지금까지 걸린 시간 (2026-12-06 사용자: "시작시간말고 지금까지 걸린시간으로")
        p = [int(x) for x in run[(setting, i)].replace("-", ":").split(":")]
        mins = round(sum(v * w for v, w in zip(reversed(p), (1, 60, 3600, 86400))) / 60)
        f = f"log_{short}_{i.replace('/', '_')}.txt"
        m = re.findall(r"\[진행\] (\d+)토큰.*?(?:평균 )?캐시 (\d+)", open(f, errors="replace").read()) if os.path.exists(f) else []
        if m and short == "fullkv": return f"도는 중 {int(m[-1][0]):,} / {mins}분째"      # 무압축은 캐시를 줄이지 않아 평균 캐시를 적지 않는다
        if m: return f"도는 중 {int(m[-1][0]):,} / {round(sum(int(x[1]) for x in m) / len(m)):,} / {mins}분째"
        ms = {"vote8": 145, "two": 152, "fullkv": 125}.get(short)          # 진행 기록이 없는 방식: 82번에서 잰 토큰당 시간으로 어림
        if not ms or (short in ("vote8", "two", "fullkv") and (setting, i) not in fakerun): return f"도는 중 (첫 진행 기록 전) / {mins}분째"   # 진행 기록을 남기는 방식인데 아직 첫 줄(512토큰) 전
        return f"도는 중 (토큰 수 볼 수 없음) / {mins}분째"      # 진행 기록이 없는 예전 경로의 실행. 걸린 시간으로 어림하지 않는다 (여러 번 빗나갔다)
    return "–"
print("| 문제 | " + " | ".join(n for n, _, _ in cols) + " |"); print("|" + "---|" * (len(cols) + 1))
for i in ids:
    print(f"| {i.replace('aime', '').replace('/', '년 ')}번 | " + " | ".join(cell(s, sh, i) for _, s, sh in cols) + " |")
print("| 정답 수 | " + " | ".join(f"{sum(bool(res[(s, i)]['correct']) for i in ids if (s, i) in res)}/{sum((s, i) in res or f'{sh}|{i}' in DER for i in ids)}" for _, s, sh in cols) + " |")
print("| 점수 | " + " | ".join(f"{sum(VERD.get(f'{sh}|{i}', 0) for i in ids if (s, i) in res and res[(s, i)]['correct']):g}" + (" (판정 전 %d)" % sum(1 for i in ids if (s, i) in res and res[(s, i)]['correct'] and f'{sh}|{i}' not in VERD) if any((s, i) in res and res[(s, i)]['correct'] and f'{sh}|{i}' not in VERD for i in ids) else "") for _, s, sh in cols) + " |")
print(open("queue.log").read().strip().splitlines()[-1], "|", open("guard_now.txt").read().strip(), "|", (open("guard.log").read().strip() if os.path.exists("guard.log") else "지킴이가 멈춘 실행 없음"))
