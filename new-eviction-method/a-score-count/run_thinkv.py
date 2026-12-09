"""비교 기준: 기존 ThinKV(유형별 양자화 + 퇴출)를 같은 문제·같은 예산으로 돌리면서, 퇴출 대상을 고르는 비용을 같이 적는다.
thinkv/ 는 고치지 않는다. 기존 실행기(thinkv/eval/run_e4.py)를 그대로 부르고, 대상 고르기에 해당하는 세 군데만 바깥에서 감싸 잰다:

  sparsity  스텝마다 희소도 재기 (thinkv.press.phi_win256_mid, 층 24)
  plan      스텝마다 구간 표 갱신과 퇴출 계획, 128스텝마다 유형 판정 (ThinKVPress.plan_step)
  pick      퇴출 때 구간에서 남길 토큰 고르기 (k-means, select_representative_tokens. 층마다, 줄이는 구간마다 한 번)

고른 뒤 캐시를 실제로 줄이는 일(남은 것을 모아 붙이기)은 넣지 않는다. 새 방법 쪽도 칸에 써넣는 일은 넣지 않았다.

  python new-eviction-method/a-score-count/run_thinkv.py --budget 1024        # 새 방법과 같은 8문제, 시드 0
  python new-eviction-method/a-score-count/run_thinkv.py --check              # 감쌀 곳이 다 있는지만 보고 끝낸다 (모델을 올리지 않는다)
그 밖의 인자는 run_e4.py 로 그대로 넘어간다. 결과: {out}/thinkv.jsonl (기본 out = 이 폴더의 result/thinkv_b{예산}),
run_e4.py 의 칸에 select_s, select_calls, select_peak_bytes, select_bytes 가 더 붙는다 (뜻은 README "고르는 비용").
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "thinkv/eval")]

import run_e4  # noqa: E402
import thinkv.press as tp  # noqa: E402
from asc import Meter  # noqa: E402
from run import IDS, cost  # noqa: E402

METER = Meter()
SEG_BYTES, PHI_BYTES = 8, 4    # 들고 있는 것의 크기(계산값): 구간 하나 = 유형·단계·길이·닫힘, 희소도 기록 하나 = float32


def timed(name, fn):
    def f(*a, **k):
        with METER(name):
            return fn(*a, **k)
    return f


def install():
    """세 군데와 생성 함수를 감싼다. 값은 건드리지 않으므로 내는 토큰은 그대로다 (test_asc.py 가 확인)."""
    tp.phi_win256_mid = timed("sparsity", tp.phi_win256_mid)
    tp.select_representative_tokens = timed("pick", tp.select_representative_tokens)
    tp.ThinKVPress.plan_step = timed("plan", tp.ThinKVPress.plan_step)
    base = run_e4.baseline

    def baseline(*a, press=None, **k):
        METER.clear()
        r = base(*a, press=press, **k)
        lg = getattr(press, "last_log", None) or {}
        # 고르려고 들고 있는 것: 구간 표(구간마다 한 줄, 모든 층이 같이 쓴다)와 희소도 기록(지금 구현은 스텝마다 하나씩 다 남긴다).
        # 토큰마다 들고 있는 것은 없다: 어느 토큰을 남길지는 퇴출 때 키 값으로 그 자리에서 정한다
        r.update(METER.fields(), select_bytes=dict(segments=SEG_BYTES * len(lg.get("labels", [])), phi=PHI_BYTES * len(lg.get("cache_len", []))))
        print(cost(r), flush=True)
        return r

    run_e4.baseline = baseline


if __name__ == "__main__":
    install()
    args = sys.argv[1:]
    if "--check" in args:
        raise SystemExit(print("감쌀 곳 확인 통과"))
    budget = args[args.index("--budget") + 1] if "--budget" in args else "1024"
    for k, v in {"--settings": "thinkv", "--seeds": "0", "--ids": IDS, "--budget": budget, "--out": str(HERE / "result" / f"thinkv_b{budget}")}.items():
        if k not in args:
            args += [k, v]
    sys.argv = [sys.argv[0], *args]
    run_e4.main()
