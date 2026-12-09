"""3단계 ThinKV 실행(thinkv/eval/run_e4.py의 "thinkv" 설정: TBQ + TBE, 예산 1024, 레이어 24 희소도 분류)을 그대로 쓰고
θ만 calib-v2/result/theta.json(33%·67% 분위수)으로 바꾼다. 문제는 3단계와 같은 AIME 2024 앞 10개, 시드 0, 최대 32768토큰.

사용: .venv-kvpress/bin/python calib-v2/run.py [--limit 10] [--max-new 32768] [--out calib-v2/result]
결과: <out>/thinkv_q3367.jsonl (한 문제 한 줄, 이미 있는 문제는 건너뛰므로 멈췄다 다시 돌려도 이어서 한다)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "thinkv/eval")]

import run_e4  # noqa: E402  (3단계 러너: 문제 고르기·생성·채점·로그 요약)

theta = tuple(json.loads((HERE / "result/theta.json").read_text())["theta"])
run_e4.SETTINGS["thinkv_q3367"] = dict(run_e4.SETTINGS["thinkv"], theta=theta)

if __name__ == "__main__":
    args = sys.argv[1:]
    defaults = {"--limit": "10", "--max-new": "32768", "--out": str(HERE / "result")}
    for k, v in defaults.items():
        if k not in args:
            args += [k, v]
    sys.argv = [sys.argv[0], "--settings", "thinkv_q3367", "--seeds", "0", *args]
    print(f"θ = {theta}", flush=True)
    run_e4.main()
