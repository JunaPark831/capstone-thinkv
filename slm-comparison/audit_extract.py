"""정답으로 채점된 실행의 풀이 글을 audit/<문제>/ 에 꺼낸다 (풀이 판정용). 이미 꺼낸 것은 건너뛰고 새로 꺼낸 것만 찍는다.
판정 값은 audit/verdicts.json: "모델|방식|문제" -> 1(타당) 또는 0.5(어거지로 맞음). 다시 푼 결과(result_b28800 등)는 "폴더:모델|방식|문제"."""
import json, glob, os
from datasets import load_dataset
H = os.path.dirname(os.path.abspath(__file__))
rows = {f"aime{y}/{int(r['id'])}": r for ds, sp, y in (("math-ai/aime26", "test", 2026), ("HuggingFaceH4/aime_2024", "train", 2024)) for r in load_dataset(ds)[sp]}
for f in sorted(glob.glob(f"{H}/result*/*/*.jsonl")):
    root, tag, method = f.split("/")[-3], f.split("/")[-2], os.path.basename(f)[:-6]
    pre = "" if root == "result" else root + ":"
    for l in open(f):
        r = json.loads(l)
        if not r["correct"] or r.get("reused"): continue      # 그대로 옮긴 실행은 원래 판정을 쓴다
        d = f"{H}/audit/{r['id'].replace('/', '_')}"; os.makedirs(d, exist_ok=True)
        row = rows[r["id"]]
        if not os.path.exists(d + "/problem.txt"):
            open(d + "/problem.txt", "w").write(f"{row['problem']}\n\nCORRECT ANSWER: {row['answer']}\n")
            if row.get("solution"): open(d + "/official_solution.txt", "w").write(row["solution"])
        fn = f"{d}/{pre.replace(':', '_')}{tag}_{method}.txt"
        if not os.path.exists(fn):
            open(fn, "w").write(r["output"])
            print(f"{pre}{tag}|{method}|{r['id']}", r["gen_len"], "상한" if r["truncated"] else "", fn)
