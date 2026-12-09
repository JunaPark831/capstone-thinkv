import sys
sys.argv = ["x"]
import importlib.util, io, contextlib, os
spec = importlib.util.spec_from_file_location("rd", os.path.join(os.path.dirname(os.path.abspath(__file__)), "replay_doc.py"))
rd = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(rd)
R32 = (91, 64, 45, 32)
print("바닥을 32 로 했을 때의 재계산 (같은 라벨·같은 생성 길이라고 가정, 프롬프트 포함)")
for s in rd.ORDER:
    for n in rd.IDS:
        r = rd.last[(s, f"aime2024/{n}")]
        a = rd.replay(r["labels"], r["input_len"], r["gen_len"])
        b = rd.replay(r["labels"], r["input_len"], r["gen_len"], retain=R32)
        print(f"{s:13s} {n} {'O' if r['correct'] else 'X'} 생성 {r['gen_len']:6d} | 바닥 8: 평균 {a['mean']:.0f} 최대 {a['mx']} | 바닥 32: 평균 {b['mean']:.0f} 최대 {b['mx']} 끝 {b['end']}")
