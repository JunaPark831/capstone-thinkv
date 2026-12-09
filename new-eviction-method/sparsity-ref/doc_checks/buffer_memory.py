"""스텝마다 라벨 + 유형별 버퍼(BufferPress)가 기존 ThinKV 보다 더 쓰는 메모리를 결과 줄의 labels_step 으로 센다. 모델 없음. 문서 7.8절.
사용: python doc_checks/buffer_memory.py [결과.jsonl]   (기본: run/thinkv_strong_perlayer_each_decoding_buffer8.jsonl)
세는 것 (층 하나 기준, 스텝마다): ① 아직 16개가 안 모여 양자화 전인 토큰  ② 열린 버퍼에 있어 퇴출 대상이 아닌 토큰  ③ 칸 → 구간 표.
기존 ThinKV 는 열린 구간이 하나라 ①은 t mod 16, ②는 (t-1) mod 128 + 1 이다."""
import json
import sys
from pathlib import Path

N = "thinkv_strong_perlayer_each_decoding_buffer8"
KV = 2 * 8 * 128          # 토큰 하나·층 하나의 값 개수 (키 + 값, KV 헤드 8개 × 128차원). DeepSeek-R1-Distill-Llama-8B
LAYERS, TAU, GROUP = 32, 128, 16
MIB = 2 ** 20


def band_series(labels):
    """한 묶음의 스텝별 (양자화 전 토큰 수, 열린 버퍼 토큰 수). 라벨이 한 스텝 늦게 붙으므로 라벨 전인 토큰 1개를 더한다."""
    c, unq, opn = dict.fromkeys("RET", 0), [], []
    for x in labels:
        c[x] += 1
        unq.append(sum(v % GROUP for v in c.values()) + 1)
        opn.append(sum(v % TAU for v in c.values()) + 1)
    return unq, opn


def main(path):
    for r in map(json.loads, filter(str.strip, open(path))):
        w = {L: n / LAYERS for L, n in r["band_layers"].items()}
        ser = {L: band_series(r["labels_step"][L]) for L in w}
        T = len(next(iter(r["labels_step"].values())))
        unq = [sum(w[L] * ser[L][0][t] for L in w) for t in range(T)]          # 층 가중 평균
        opn = [sum(w[L] * ser[L][1][t] for L in w) for t in range(T)]
        old_unq = [(t + 2) % GROUP for t in range(T)]
        old_opn = [(t + 1) % TAU + 1 for t in range(T)]
        mean = lambda v: sum(v) / len(v)
        full = KV * 2 * LAYERS                                                 # 토큰 하나를 16비트로 둘 때 32개 층의 바이트
        cache = r["mean_cache_len"] * KV * r["avg_bits"] / 8 * LAYERS
        print(f"{r['id']}  생성 {r['gen_len']}토큰, 평균 캐시 {r['mean_cache_len']:.0f}칸 × {r['avg_bits']:.2f}비트 = {cache / MIB:.1f} MiB")
        print(f"  ① 양자화 전 토큰 (층당)   버퍼 평균 {mean(unq):5.1f} 최대 {max(max(s[0]) for s in ser.values()):3d} | 기존 평균 {mean(old_unq):5.1f} 최대 {max(old_unq):3d}"
              f" | 16비트로 두는 값: {mean(unq) * full / MIB:.2f} MiB vs {mean(old_unq) * full / MIB:.2f} MiB")
        print(f"  ② 열린 버퍼 토큰 (층당)   버퍼 평균 {mean(opn):5.1f} 최대 {max(max(s[1]) for s in ser.values()):3d} | 기존 평균 {mean(old_opn):5.1f} 최대 {max(old_opn):3d}")
        slots = r["cache_len_avg"] * LAYERS
        print(f"  ③ 칸 → 구간 표           끝 캐시 {r['cache_len_avg']:.0f}칸 × 32층: 지금 코드(8바이트) {slots * 8 / MIB:.2f} MiB, 2바이트로 두면 {slots * 2 / MIB:.2f} MiB"
              f" | 예산 3000 이 다 차면 {3000 * LAYERS * 8 / MIB:.2f} / {3000 * LAYERS * 2 / MIB:.2f} MiB")
        print(f"  ④ 구간 목록              닫힌 구간 {sum(len(v) for v in r['closed_types'].values())}개 (묶음 {len(w)}개 합) × 숫자 3개 | 기존은 구간 {-(-r['gen_len'] // TAU)}개")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "run" / f"{N}.jsonl")
