"""'자주 본 토큰 남기기'(run_mac_freq) 결과를 같은 Mac 의 K-평균 실행(run_mac_keep4)과 나란히 본다. 모델은 올리지 않고 결과 파일과 토크나이저만 읽는다.
같은 장치·같은 시드면 처음 줄이기 전까지 출력이 글자까지 같아야 한다(고르는 기준 말고는 같다는 확인). 공통 앞부분을 토큰 수로 낸다.
  HF_HUB_OFFLINE=1 .venv-kvpress/bin/python new-eviction-method/sparsity-ref/doc_checks/freq_pair.py [문제 번호 ...]
"""
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parents[1]
SET = "thinkv_strong_perlayer_each_decoding_buffer8_vote31"
MODEL = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
load = lambda p: {json.loads(l)["id"].split("/")[-1]: json.loads(l) for l in open(p)} if p.exists() else {}
new, old = load(HERE / "run_mac_freq" / f"{SET}_freq.jsonl"), load(HERE / "run_mac_keep4" / f"{SET}.jsonl")
tok = AutoTokenizer.from_pretrained(MODEL)
ntok = lambda s: len(tok(s, add_special_tokens=False).input_ids)
for i in sys.argv[1:] or sorted(new):
    r, k = new.get(i), old.get(i)
    if not r:
        print(f"{i}번: 새 방식 결과가 아직 없다")
        continue
    f, p = r["freq"], r["tpot_parts_ms"]
    print(f"== {i}번 새 방식: {'정답' if r['correct'] else '오답'} | 생성 {r['gen_len']:,}토큰 | 끝 캐시 {r['cache_len']:,} | KV 잡은 {r['kv_bytes_alloc'] / 2 ** 20:.1f}MB, 살아 있는 {r['kv_bytes_live'] / 2 ** 20:.1f}MB "
          f"(그중 점수 {f['score_bytes_live'] / 2 ** 20:.2f}MB) | 프로세스 최대 "
          + (f"{r['footprint_peak_bytes'] / 2 ** 30:.1f}GB" if r.get("footprint_peak_bytes") else f"{r['rss_peak_bytes'] / 2 ** 30:.1f}GB (GPU·압축분 빠진 값)"))
    print(f"   토큰당 {r['tpot_ms']['mean']:.0f}ms = 어텐션 {p['attention']:.0f} + 희소도 재기 {p['measure']:.0f} + 캐시 관리 {p['manage']:.0f} + 점수 기록 {p['score']:.1f} + 나머지 {p['rest']:.0f} | 고르는 시간 합 {r['select_s']:.2f}초 "
          f"| 커널 {r['attn_kernel']}(스레드 설정 {r['attn_threads_env']}) 모델 {r['model_device']} 코드 {r['code']}")
    L = f["layers"]                                    # 층마다: 고른 횟수, 후보, 버린 수, 나이 순위 합, 남긴 점수 합, 버린 점수 합, 경계 동점, 4비트 [셀 수 있었던, 봤다], 2비트 [같은 둘]
    share = lambda x, a, b: f"{x[b] / x[a]:.2f}" if x[a] else "-"
    print(f"   고르기 {f['picks']:,}번, 그중 경계 동점 {f['ties']:,}번({f['ties'] / max(f['picks'], 1):.0%}) | 버린 토큰의 나이 순위 평균 {f['dropped_age_rank']:.2f} (0.5 = 나이와 무관) | '봤다' 비율 전체 {f['seen_share']:.2f}")
    print("   층별 '봤다' 비율 (4비트/2비트), 동점 비율, 버린 토큰 나이 순위: " + "  ".join(
        f"{l}층 {share(L[l], 7, 8)}/{share(L[l], 9, 10)}, {L[l][6] / max(L[l][0], 1):.0%}, {L[l][3] / max(L[l][2], 1):.2f}" for l in (0, 3, 9, 14, 19, 24, 30, 31)))
    if k:
        a, b = r["output"], k["output"]
        n = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        pk = k["tpot_parts_ms"]
        print(f"   같은 Mac 의 K-평균: {'정답' if k['correct'] else '오답'} | 생성 {k['gen_len']:,}토큰 | 끝 캐시 {k['cache_len']:,} | 살아 있는 {k['kv_bytes_live'] / 2 ** 20:.1f}MB | 토큰당 {k['tpot_ms']['mean']:.0f}ms "
              f"(어텐션 {pk['attention']:.0f}, 캐시 관리 {pk['manage']:.0f}) | 고르는 시간 합 {k.get('select_s', float('nan')):.2f}초")
        print(f"   출력 공통 앞부분: {n:,}글자 = {ntok(a[:n]):,}토큰 (처음 줄이기 전까지는 같아야 한다. 수십 글자뿐이면 장치나 코드가 다른 것이다)")
    else:
        print("   같은 Mac 의 K-평균 실행이 없다 (서버 실행만 있다: 장치가 달라 글자 비교는 못 한다)")
