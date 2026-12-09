"""grade()가 생각 안의 JSON을 답으로 채점하는지 본다. 저장소 파일은 읽기만 한다(pilot.grade, pilot.solve 를 그대로 부른다)."""
import json
import sys

ROOT = "~/dev/thinkv-kvpress"
sys.path[:0] = [ROOT + "/finance/gpu"]
import pilot

cases = {c["id"]: c for c in pilot.load_cases()}
ans = {k: pilot.solve(c) for k, c in cases.items()}
FORMAT = pilot.ASK.split("\n\n")[-1]          # 프롬프트 맨 끝의 출력 형식 한 줄
assert FORMAT.startswith("{") and FORMAT.endswith("}"), FORMAT


def final_json(a, **over):
    d = {k: v for k, v in a.items() if k != "근거"}
    d.update(over)
    return json.dumps(d, ensure_ascii=False)


def show(tag, text, a):
    ok, got = pilot.grade(text, a)
    # pilot.py 242~252줄이 결과 줄과 화면에 적는 값 그대로
    print(f"{tag:58s} parsed={got is not None!s:5s} n_ok={sum(ok.values())}/11 판정={ok.get('판정')}")
    return ok, got


print("== A. 생각 안에서 출력 형식만 되뇌고 상한에서 잘린 출력 (</think> 없음, 최종 답 없음)")
for cid in cases:
    text = ("Okay, so I need to review this merger case. 먼저 합병가액을 구해야 한다.\n"
            f"The final output must be a single JSON like {FORMAT}\n"
            "먼저 합병법인의 기준시가를 계산하면 ... (계산이 길어지다 8000토큰에서 끊김) 따라서 1개월 평균은")
    ok, got = show(f"A/{cid} (R1-8B 꼴: <think> 없이 시작)", text, ans[cid])
    print("     맞았다고 기록된 항목:", [k for k, v in ok.items() if v])
    ok, got = show(f"A/{cid} (Qwen3 꼴: <think>로 시작)", "<think>\n" + text, ans[cid])

print("\n== B. 생각 안의 초안이 정답과 같고, 최종 답 없이 잘린 출력")
for cid in cases:
    text = "<think>\n계산을 마쳤다. 초안: " + final_json(ans[cid]) + "\n다시 검산해 보자. 합병비율은 ... (끊김)"
    show(f"B/{cid}", text, ans[cid])

print("\n== C. 생각 안 초안은 틀렸고, 최종 답은 중첩 괄호라 정규식에 안 걸리는 출력 (잘리지 않음)")
cid = "medium1"
wrong = final_json(ans[cid], 판정="승인", 신주수=1)
nested = '{"결과": ' + final_json(ans[cid]) + ', "근거": {"조항": ["제6조"]}}'          # 바깥 괄호 + 안쪽 괄호
nested2 = final_json(ans[cid])[:-1] + ', "근거": {"가액": "제6조"}}'                   # 정답 JSON 안에 중첩 객체 하나
for tag, fin in (("C1 최종 답이 바깥 객체로 감싸짐", nested), ("C2 최종 답 안에 중첩 객체", nested2)):
    text = "<think>\n초안: " + wrong + "\n아니다, 다시 계산한다 ...\n</think>\n\n" + fin
    ok, got = show(tag, text, ans[cid])
    print("     채점된 것이 생각 안의 초안인가:", got == json.loads(wrong), "| 채점된 판정:", got and got.get("판정"),
          "| 정답 판정:", ans[cid]["판정"])
# 비교: C1은 바깥 괄호가 있어도 안쪽 객체가 정규식에 걸려 최종 답이 채점된다(영향 없음). C2만 초안으로 떨어진다.

print("\n== D. 최종 답 JSON이 닫는 괄호 앞에서 잘린 출력 (생각 안 초안은 틀림)")
text = "<think>\n초안: " + wrong + "\n다시 계산한다 ...\n</think>\n\n" + final_json(ans[cid])[:-25]
ok, got = show("D", text, ans[cid])
print("     채점된 것이 생각 안의 초안인가:", got == json.loads(wrong))

print("\n== E. 대조: 생각 안 초안은 틀렸고 최종 답이 정상으로 나온 출력 (지금 코드도 최종 답을 채점해야 한다)")
text = "<think>\n초안: " + wrong + "\n아니다 ...\n</think>\n\n" + final_json(ans[cid])
show("E", text, ans[cid])

print("\n== F. 대조: 생각에 JSON 꼴이 전혀 없이 잘린 출력 (parsed=False 가 맞다)")
show("F", "<think>\n합병가액을 계산하면 42,000원이고 ... (끊김)", ans["easy1"])

print("\n== G. 제안된 수정(마지막 </think> 뒤에서만 찾기)을 같은 입력에 적용")


def grade_fixed(text, a):
    head, sep, tail = text.rpartition("</think>")
    if not sep:
        return {}, None, False
    ok, got = pilot.grade(tail, a)
    return ok, got, True


for tag, text, a in (
    ("G/A 형식만 되뇌고 잘림", "<think>\nThe final output must be " + FORMAT + "\n계산 ... (끊김)", ans["easy1"]),
    ("G/B 초안=정답, 잘림", "<think>\n초안: " + final_json(ans["easy1"]) + "\n검산 ... (끊김)", ans["easy1"]),
    ("G/C2 최종 답 안에 중첩 객체", "<think>\n초안: " + wrong + "\n</think>\n\n" + nested2, ans[cid]),
    ("G/E 정상", "<think>\n초안: " + wrong + "\n</think>\n\n" + final_json(ans[cid]), ans[cid]),
):
    ok, got, closed = grade_fixed(text, a)
    print(f"{tag:58s} think_closed={closed!s:5s} parsed={got is not None!s:5s} n_ok={sum(ok.values())}/11")
