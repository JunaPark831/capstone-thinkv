"""금융 과업 실행: 합병 심의 문제를 모델 2개와 압축 설정 3개의 조합으로 돌린다 (finance/docs/finance_rag_design.md 7절).

문제는 finance/gpu/cases.json(쉬움·보통·어려움 3개씩)에 있고, 정답은 이 파일의 solve()가 낸다.
프롬프트의 법령·규정 부분은 pgvector 검색으로 조립한다(finance/gpu/ragdb.py). DB가 떠 있고 조각이 들어 있어야 한다.

조합 = 모델 × 설정 (2026-11-25 사용자 결정)
  모델   small = 3B 이하(기본 Qwen3-1.7B),  8b = DeepSeek-R1-Distill-Llama-8B
  설정   fullkv    압축 없음
         periodic  사고 유형을 주기적으로 붙여 양자화 + 퇴출
         thinkv    희소도로 사고 유형을 판정해 양자화 + 퇴출 (경계값과 측정 층은 8B로 보정한 값)
  기본 실행은 조합 5개다. 1.7B는 보정한 적이 없어 thinkv를 뺀다(small_thinkv는 --settings로 고르면 돈다).

  python finance/gpu/pilot.py --check                       # 정답만 출력 (모델 없이). 채점기 확인도 함께 돈다
  python finance/gpu/pilot.py --check-file 내문제.json        # 다른 문제 파일의 정답 출력
  python finance/gpu/pilot.py --settings 8b_fullkv --limit 2 --max-new 50 --out /tmp/smoke     # 점검: 8B가 GPU에 들어가는지
  python finance/gpu/pilot.py                               # GPU: 조합 5개 × 문제 9개 = 45번, 결과는 finance/gpu/result/{조합}.jsonl
이미 끝난 (조합, 문제, 시드)는 건너뛴다. 그래서 점검은 반드시 --out을 다른 폴더로 준다(같은 폴더에 쓰면 본 실행이 그 문제를 건너뛴다).

GPU 메모리: 모든 설정이 어텐션 행렬을 통째로 만드는 구현(eager_sparsity)을 쓴다. 프롬프트 첫 계산에서 층마다
(헤드 수 × P × P) 행렬이 원소당 약 10바이트로 잡혀 여기서 최고점이 나온다(계산값, GPU 실측 아님). 프롬프트가 7천 토큰대이면
8B는 약 33GiB, 1.7B는 약 16GiB다. 8B를 돌리려면 GPU 한 장이 48GB급이어야 한다(24GB 두 장은 안 된다). 8B를 먼저 돌린다.
"""
import argparse
import json
import re
import sys
import time
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent        # finance/gpu
ROOT = HERE.parent.parent                     # 레포 루트
EOK = 100_000_000                             # 1억 원
DF = {8: (.926, .857, .794, .735, .681), 9: (.917, .842, .772, .708, .650), 10: (.909, .826, .751, .683, .621),
      11: (.901, .812, .731, .659, .593), 12: (.893, .797, .712, .636, .567), 13: (.885, .783, .693, .613, .543),
      14: (.877, .769, .675, .592, .519)}                      # 규정 부록 1
RATE = {"제조업": 10, "정보기술업": 12, "유통업": 9, "서비스업": 9}
MONEY = {"A": ("ni", "ebitda", "op", "interest", "netdebt", "equity", "assets"),
         "B": ("op", "op_prev", "oneoff", "oneoff_prev", "trading", "ni", "ebitda", "interest", "netdebt", "equity", "assets"),
         "deal": ("other_debt", "integration")}                # 문제 파일에서 억 원으로 적는 항목


def won(x):
    """억 원 → 원(정수). 문제 파일의 금액은 억 원이다."""
    v = F(str(x)) * EOK
    assert v.denominator == 1, x
    return int(v)


def load_cases(path=HERE / "cases.json"):
    """문제 파일을 읽어 금액을 원 단위 정수로 바꾼다. 주식 수와 주가는 그대로(주, 원)다."""
    cases = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = cases if isinstance(cases, list) else [cases]
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)), f"문제 번호가 겹친다: {ids}"       # 검색 결과와 이어 돌리기가 번호로 구분한다
    for c in cases:
        # 글자가 조금만 달라도 오류 없이 다른 정답이 나오는 값들은 여기서 막는다
        assert c["B"]["industry"] in {*RATE, "바이오", "기타"}, f"{c['id']}: 모르는 업종 {c['B']['industry']}"
        assert all(kind in ("비용", "매출") for kind, *_ in c["deal"].get("synergy", [])), f"{c['id']}: 시너지 종류는 비용 또는 매출"
        assert not c["A"].get("finance"), f"{c['id']}: 금융업(제25조) 건은 질문 틀과 채점 항목에 그 비율 칸이 없어 아직 받지 않는다"
        for part, keys in MONEY.items():
            for k in keys:
                if k in c[part]:
                    c[part][k] = won(c[part][k])
        B, D = c["B"], c["deal"]
        for k in ("nav_adj", "fcf"):
            if k in B:
                B[k] = [won(x) for x in B[k]]
        D["synergy"] = [(kind, won(x), proof) for kind, x, proof in D.get("synergy", [])]
        D["contingent"] = [(won(x), counted) for x, counted in D.get("contingent", [])]
    return cases


def rnd(x, n):
    """소수점 n+1째 자리에서 반올림한 분수 (0.5는 0에서 먼 쪽으로)."""
    x = F(x)
    s = (abs(x) * 10 ** n + F(1, 2)).__floor__()
    return F(s if x >= 0 else -s, 10 ** n)


def solve(c):
    """투팍 그룹 합병 투자심의 기준을 그대로 옮긴 정답 계산기. 금액은 원 단위 정수, 계산은 분수로 정확히 한다."""
    A, B, D = c["A"], c["B"], c["deal"]
    bio = B["industry"] == "바이오"
    pa = sum(A["prices"]) // 3                                               # 제6조: 합병법인은 기준시가 (제27조 1항: 원 미만 버림)
    if B["listed"]:
        op1, op0 = B["op"] + B.get("oneoff", 0), B["op_prev"] + B.get("oneoff_prev", 0)   # 제7조 2항: 일회성 손익 제외
        adj = (5 if op1 > 0 and op0 > 0 else -5 if op1 <= 0 else 0) \
            + (3 if B["held"] * 2 >= B["shares"] else 0) + (-2 if B["trading"] < 5 * EOK else 0)
        adj = max(-10, min(10, adj))                                         # 제8조
        pb = sum(B["prices"]) // 3 * (100 + adj) // 100                      # 제27조 2항
    else:
        nav_ps = (B["equity"] + sum(B["nav_adj"])) // B["shares"]            # 제10조, 시행세칙 제5조
        r = (13 if bio else RATE.get(B["industry"], 10)) + (1 if B["debt_ratio"] > 200 else 0)   # 제12조, 제26조
        df = [F(str(x)) for x in DF[r]]
        pv = sum(f * d for f, d in zip(B["fcf"], df)) + B["fcf"][4] * F(101, 100) / F(r - 1, 100) * df[4]   # 제11조
        earn_ps = pv // B["shares"]
        pb = int((nav_ps + F(3, 2) * earn_ps) / F(5, 2))                     # 제13조, 시행세칙 제4조 (1 대 1.5)
        pa = max(pa, A["equity"] // A["shares"])                             # 제9조
    ratio = rnd(F(pb, pa), 4)                                                # 제27조 3항
    elig = B["shares"] - B["held"] - B.get("treasury", 0)                    # 시행령 제176조의5 7항
    cash_sh = int(elig * F(str(D.get("cash_ratio", 0))))                     # 제18조 3항
    cash, new_sh = cash_sh * pb, int((elig - cash_sh) * ratio)               # 제18조 4항, 1·2항
    debt = cash + D.get("other_debt", 0)                                     # 제14조 2항
    rate = F(str(D["rate"])) if "rate" in D else F(6, 100)                   # 제16조
    conting = sum(x for x, counted in D["contingent"] if counted)            # 제14조 3항
    interest = A["interest"] + B["interest"] + debt * rate
    assert interest > 0, "이자비용이 0이면 이자보상배율을 낼 수 없다"
    lev = rnd(F(A["netdebt"] + B["netdebt"] + debt + conting, A["ebitda"] + B["ebitda"]), 2)
    cov = rnd(F(A["op"] + B["op"]) / interest, 2)
    syn = sum(x * (F(7, 10) if kind == "비용" else 0 if bio else F(3, 10)) for kind, x, proof in D["synergy"] if proof)   # 제19조
    tax = F(78, 100)                                                         # 제22조
    base = A["ni"] + B["ni"] - debt * rate * tax                             # 제23조
    n = A["shares"] + new_sh
    eps0 = A["ni"] // A["shares"]
    eps1 = int((base - D.get("integration", 0) * tax) // n)                  # 1년차: 시너지 0%, 통합 비용 전액
    eps2 = int((base + syn * F(1, 2) * tax) // n)                            # 제20조: 2년차 50%
    if A.get("finance"):                                                     # 제25조
        fail = rnd(F(A["equity"] + new_sh * pa, A["assets"] + B["assets"]) * 100, 2) < 8
    else:
        fail = lev > 3 or cov < 4                                            # 제27조 8항: 맞춘 값으로 비교
    big = new_sh * 10 > A["shares"] * 3 or (new_sh * pa + cash) * 4 > A["equity"]     # 제17조, 제24조 3호
    verdict = "반려" if fail or eps2 < eps0 else "경영위원회 회부" if big else "조건부 승인" if eps1 < eps0 else "승인"
    used = ["합병심의/제3조", "합병심의/제4조", "합병심의/제6조", "합병심의/제17조", "합병심의/제18조", "합병심의/제23조", "합병심의/제24조", "합병심의/제27조",
            "시행령/제176조의5/1", "시행령/제176조의5/7"]                    # 이 건을 푸는 데 쓴 조항 (검색 채점용)
    used += ["합병심의/제7조", "합병심의/제8조"] if B["listed"] else [
        "합병심의/제9조", "합병심의/제10조", "합병심의/제11조", "합병심의/제12조", "합병심의/제13조", "합병심의/부록1",
        "세칙/제4조/0", "세칙/제5조/1", "세칙/제5조/2", "세칙/제6조/0"]
    used += ["합병심의/제25조"] if A.get("finance") else ["합병심의/제14조", "합병심의/제15조"]
    for cond, arts in ((debt and "rate" not in D, ["합병심의/제16조"]), (D["synergy"], ["합병심의/제19조", "합병심의/제20조"]),
                       (D.get("integration"), ["합병심의/제21조"]), (bio, ["합병심의/제26조"]),
                       (debt or D["synergy"] or D.get("integration"), ["합병심의/제22조"])):
        used += arts if cond else []
    return {"근거": used, "합병가액_합병법인": pa, "합병가액_피합병법인": pb, "합병비율": float(ratio), "신주수": new_sh,
            "합병교부금_억": float(rnd(F(cash, EOK), 2)), "주당이익_합병전": eps0, "주당이익_1년차": eps1, "주당이익_2년차": eps2,
            "차입배수": float(lev), "이자보상배율": float(cov), "판정": verdict}


ASK = """위 [법령]과 [내부 규정]에 따라 [합병 검토 메모]의 건을 심의하라. 단계별로 계산 과정을 보인 뒤, 마지막에 아래 형식의 JSON 하나만 출력하라. 금액 단위는 원이고 합병교부금만 억 원(소수점 둘째 자리까지)이다. 판정은 "반려", "경영위원회 회부", "조건부 승인", "승인" 가운데 하나다.

{"합병가액_합병법인": 0, "합병가액_피합병법인": 0, "합병비율": 0.0, "신주수": 0, "합병교부금_억": 0.0, "주당이익_합병전": 0, "주당이익_1년차": 0, "주당이익_2년차": 0, "차입배수": 0.0, "이자보상배율": 0.0, "판정": ""}"""
TOL = {"합병가액_합병법인": 0, "합병가액_피합병법인": 0, "합병비율": 0, "신주수": .001, "합병교부금_억": .005,
       "주당이익_합병전": 0, "주당이익_1년차": .0005, "주당이익_2년차": .0005, "차입배수": .005, "이자보상배율": .005}
# 주당이익 허용 오차는 0.05%다. 0.5%로 두면 이자나 통합 비용에 세금을 반영하지 않은 답도 맞은 것으로 센다(검토에서 확인)
THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")                           # 숫자 사이의 천 단위 쉼표 (1,504,350)


def grade(text, ans):
    """생각이 끝난 뒤(마지막 </think> 뒤)의 마지막 JSON을 정답과 비교한다. 돌려주는 것: (항목별 정오, 파싱한 답 또는 None).
    생각이 닫히지 않았으면(생성 상한에서 잘림) 채점하지 않는다. 생각 안의 초안이나 되뇐 출력 형식을 답으로 세지 않으려는 것이다."""
    _, closed, tail = text.rpartition("</think>")
    got, tail, dec = None, THOUSANDS.sub("", tail), json.JSONDecoder()
    for i in reversed([m.start() for m in re.finditer(r"\{", tail)] if closed else []):
        try:
            obj = dec.raw_decode(tail[i:])[0]                                    # 안쪽 괄호에서 시작하면 판정이 없어 넘어간다
        except ValueError:
            continue
        if isinstance(obj, dict) and "판정" in obj:
            got = obj
            break
    if got is None:
        return {}, None
    ok = {"판정": re.sub(r"\s", "", str(got["판정"])) == ans["판정"].replace(" ", "")}
    for k, tol in TOL.items():
        try:
            v = got[k]
            v = float(re.sub(r"[^\d.eE+-]", "", v) if isinstance(v, str) else v)   # "42,000원", "3.06배" 같은 글자 값도 받는다
            ok[k] = abs(v - ans[k]) <= tol * abs(ans[k]) + 1e-9
        except (KeyError, TypeError, ValueError, OverflowError):
            ok[k] = False
    return ok, got


def selftest(cases):
    """채점기 확인: 정답을 여러 모양으로 적은 출력은 만점, 생각이 닫히지 않은 출력은 채점하지 않음."""
    for c in cases:
        ans = solve(c)
        js = json.dumps({k: v for k, v in ans.items() if k != "근거"}, ensure_ascii=False)
        comma = re.sub(r'("신주수": )(\d+)', lambda m: f'{m[1]}{int(m[2]):,}', js)                 # 천 단위 쉼표
        unit = js.replace(f'"합병가액_합병법인": {ans["합병가액_합병법인"]}', f'"합병가액_합병법인": "{ans["합병가액_합병법인"]:,}원"')
        nested = js[:-1] + ', "근거": {"조항": "제24조"}}'                                            # 안쪽 괄호
        for out in (js, comma, unit, nested, js.replace(ans["판정"], ans["판정"].replace(" ", ""))):
            ok, got = grade('생각 {"판정": "반려", "합병비율": 0.0} </think>\n답:\n```json\n' + out + "\n```", ans)
            assert got and sum(ok.values()) == 11, (c["id"], out, ok)
        assert grade("생각만 하다 잘림 " + js, ans) == ({}, None), c["id"]
        wrong = dict(json.loads(js), 주당이익_1년차=int(ans["주당이익_1년차"] * 1.002))                # 0.2% 어긋난 주당이익
        assert grade("</think>" + json.dumps(wrong, ensure_ascii=False), ans)[0]["주당이익_1년차"] is False, c["id"]
    print(f"채점기 확인 통과 ({len(cases)}문제)")


COMBOS = {  # 이름 -> (모델, 라벨 방식 또는 None = 압축 없음)
    "small_fullkv": ("small", None), "small_periodic": ("small", "periodic"), "small_thinkv": ("small", "sparsity"),
    "8b_fullkv": ("8b", None), "8b_periodic": ("8b", "periodic"), "8b_thinkv": ("8b", "sparsity"),
}


def finished(path):
    """이미 끝난 (문제, 시드) 집합."""
    if not path.exists():
        return set()
    return {(r["id"], r["seed"]) for r in map(json.loads, filter(str.strip, path.open(encoding="utf-8")))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="정답만 출력")
    ap.add_argument("--check-file", help="이 문제 파일의 정답만 출력")
    ap.add_argument("--settings", default="small_fullkv,small_periodic,8b_fullkv,8b_periodic,8b_thinkv")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--max-new", type=int, default=8000)
    ap.add_argument("--think-budget", type=int, default=1024, help="퇴출 예산 = 프롬프트 토큰 수 + 이 값")
    ap.add_argument("--model-8b", default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    ap.add_argument("--model-small", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--layer", type=int, default=24, help="thinkv 설정의 희소도 측정 층 (8B로 보정한 값)")
    ap.add_argument("--limit", type=int, help="앞에서 몇 문제만 (점검용)")
    ap.add_argument("--out", default=str(HERE / "result"))
    a = ap.parse_args()
    cases = load_cases(a.check_file) if a.check_file else load_cases()
    if a.check or a.check_file:
        for c in cases:
            print(c["id"], json.dumps(solve(c), ensure_ascii=False))
        return selftest(cases)
    cases = cases[:a.limit]

    sys.path[:0] = [str(ROOT), str(ROOT / "thinkv" / "eval")]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import thinkv.press as tp                       # eager_sparsity 어텐션 등록
    from run_e4 import log_summary
    from thinkv.press import ThinKVPress

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = a.settings.split(",")
    if "small_thinkv" in names:
        print("주의: small_thinkv는 8B로 보정한 측정 층과 경계값을 작은 모델에 그대로 쓴다. 라벨에 근거가 없다(보정 전).", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "mps"                    # mps는 Mac에서 짧게 점검할 때만
    import ragdb                                    # 프롬프트의 법령·규정 부분은 pgvector 검색으로 조립한다
    embed = ragdb.Embedder()
    with ragdb.connect() as conn:
        sha = ragdb.built(conn)["sha"][:12]         # 어느 조각 파일로 만든 DB인지 결과에 남긴다
        found = {c["id"]: ragdb.retrieve(conn, embed, c["memo"], ASK) for c in cases}
    wrong = {i: r["book"] for i, r in found.items() if r["book"] != "합병심의"}
    assert not wrong, f"합병 심의 메모인데 다른 규정집을 골랐다: {wrong}"
    del embed                                       # 임베딩 모델을 내리고 나서 LLM을 올린다
    if dev == "cuda":
        torch.cuda.empty_cache()

    # 모델은 한 번에 하나만 올린다. 메모리를 더 쓰는 8B를 먼저 돌려, GPU가 작으면 시작하자마자 드러나게 한다
    for size, repo in (("8b", a.model_8b), ("small", a.model_small)):
        mine = [n for n in names if COMBOS[n][0] == size]
        if not mine:
            continue
        tok = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map=dev,
                                                     attn_implementation="eager_sparsity")
        if any(COMBOS[n][1] == "sparsity" for n in mine):
            assert 0 <= a.layer < model.config.num_hidden_layers, f"측정 층 {a.layer}이 {repo}에 없다 (층 {model.config.num_hidden_layers}개)"
        eos = model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        prompt = {c["id"]: tok.apply_chat_template(
            [{"role": "user", "content": f"{ragdb.render(found[c['id']]['chunks'])}\n\n{c['memo']}\n\n{ASK}"}],
            add_generation_prompt=True, return_tensors="pt", return_dict=True) for c in cases}
        longest = max(x["input_ids"].shape[1] for x in prompt.values())
        if dev == "cuda":                           # 첫 계산의 어텐션 행렬: 헤드 수 × P × P, 원소당 약 10바이트 (계산값)
            need = (torch.cuda.memory_allocated() + 10 * model.config.num_attention_heads * longest ** 2) / 2**30 + 3
            total = torch.cuda.get_device_properties(0).total_memory / 2**30
            print(f"{repo}: 가장 긴 프롬프트 {longest}토큰, 예상 최고 메모리 약 {need:.0f}GiB / GPU {total:.0f}GiB"
                  + (" ← 모자랄 수 있다. 죽으면 더 큰 GPU가 필요하다" if need > total else ""), flush=True)
        for seed in map(int, a.seeds.split(",")):
            for name in mine:
                labels, path = COMBOS[name][1], out / f"{name}.jsonl"
                done = finished(path)
                for c in cases:
                    if (c["id"], seed) in done:
                        print(f"{name:14s} seed{seed} {c['id']:8s} 이미 있어 건너뜀 ({path})", flush=True)
                        continue
                    ans, hit, ids = solve(c), found[c["id"]], prompt[c["id"]].to(dev)
                    P = ids["input_ids"].shape[1]
                    # 주기적 라벨은 희소도를 재지 않는다(layer=-1)
                    press = labels and ThinKVPress(seed=seed, quant="tbq", labels=labels, budget=P + a.think_budget,
                                                   layer=a.layer if labels == "sparsity" else -1)
                    if not press:
                        tp.MEASURE_LAYER = -1
                    torch.manual_seed(seed)
                    if dev == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                    t = time.perf_counter()
                    with torch.no_grad(), (press(model) if press else torch.no_grad()):
                        g = model.generate(**ids, max_new_tokens=a.max_new, do_sample=True, temperature=0.6, top_p=0.95,
                                           pad_token_id=tok.eos_token_id, return_dict_in_generate=True)
                    sec = time.perf_counter() - t
                    seq = g.sequences[0]
                    text = tok.decode(seq[P:], skip_special_tokens=True)
                    ok, got = grade(text, ans)
                    # peak_gb는 프롬프트 첫 계산이 정한다(설정 사이의 KV 차이는 여기 안 보인다). KV 절감은 input_len·cache_len·labels로 계산한다
                    row = {"id": c["id"], "level": c["level"], "setting": name, "model": repo, "seed": seed, "input_len": P,
                           "gen_len": len(seq) - P, "truncated": seq[-1].item() not in eos, "think_closed": "</think>" in text,
                           "seconds": round(sec, 1), "tok_per_s": round((len(seq) - P) / sec, 2),
                           "cache_len": g.past_key_values.layers[0].keys.shape[2],
                           "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else None,
                           "max_new": a.max_new, "think_budget": a.think_budget if labels else None,
                           "layer": a.layer if labels == "sparsity" else None,
                           "parsed": got is not None, "ok": ok, "n_ok": sum(ok.values()), "answer": ans, "got": got,
                           "emb": ragdb.EMB, "chunks_sha": sha, "retrieved": {k: hit[k] for k in ("book", "scores", "cited", "similar")},
                           "n_chunks": len(hit["chunks"]), **log_summary(press), "output": text}
                    with path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    print(f"{name:14s} seed{seed} {c['id']:8s} 입력={P} 생성={row['gen_len']} 잘림={row['truncated']} "
                          f"JSON={row['parsed']} 맞은항목={row['n_ok']}/11 판정={ok.get('판정')} {sec:.0f}s", flush=True)
                    del g, seq                      # 이 생성의 캐시를 다음 첫 계산 전에 놓아 준다
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
