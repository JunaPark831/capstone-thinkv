"""법령 원문(HTML)과 내부 규정(md)을 항 단위 조각으로 자른다 → finance/rag/chunks.jsonl

  python finance/rag/build_chunks.py                          # 조각 파일을 다시 만든다
  python finance/rag/build_chunks.py --show 시행령/제176조의5    # 한 조의 조각을 눈으로 확인

원문은 finance/rag/raw/*.html.gz 다. 국가법령정보센터(law.go.kr)에서 2026-11-23에 받은 본문 그대로다.
자르는 규칙(2026-11-25 사용자 결정): 항상 항 단위. 호·목은 그 항에 붙인다. 항이 없는 조는 조 하나가 한 조각이다.
조각 번호는 "문서/조/항"이다. 항이 없으면 항 자리에 0을 쓴다. 예: 시행령/제176조의5/7, 세칙/제4조/0, 합병심의/부록1/0
내부 규정집은 과업마다 한 권이다(2026-11-25 사용자 결정: 합병 심의 말고도 기기 안에서 할 과업을 더 넣는다).
규정집이 "법 제165조의5제3항"처럼 번호로 가리킨 법령 조항은 조각 번호로 풀어 refs에 적어 둔다. 검색이 이것을 따라간다.
"""
import argparse
import gzip
import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = [
    dict(doc="법", title="자본시장과 금융투자업에 관한 법률", kind="법률", grade=0, raw="raw/법률.html.gz",
         version="시행 2026. 11. 13. 법률 제21647호", source="https://www.law.go.kr/LSW/lsInfoR.do?lsiSeq=285957"),
    dict(doc="시행령", title="자본시장과 금융투자업에 관한 법률 시행령", kind="법령", grade=0, raw="raw/시행령.html.gz",
         version="시행 2026. 11. 13. 대통령령 제36823호", source="https://www.law.go.kr/LSW/lsInfoR.do?lsiSeq=291669"),
    dict(doc="규정", title="증권의 발행 및 공시 등에 관한 규정", kind="고시", grade=0, raw="raw/규정.html.gz",
         version="시행 2026. 11. 13. 금융위원회고시 제2026-48호",
         source="https://www.law.go.kr/LSW/admRulInfoR.do?admRulSeq=2100000287734"),
    dict(doc="세칙", title="증권의 발행 및 공시 등에 관한 규정 시행세칙", kind="세칙", grade=0, raw="raw/세칙.html.gz",
         version="시행 2025. 6. 2. 금융감독원세칙", source="https://www.law.go.kr/LSW/admRulInfoR.do?admRulSeq=2200000107389"),
    # 내부 규정집: 과업마다 한 권. grade 1 = 대외비. title은 md 첫 줄("# 제목")과 같아야 한다
    dict(doc="합병심의", title="투팍 그룹 계열회사 합병 투자심의 기준", kind="내부규정", grade=1,
         md="투팍그룹_합병투자심의기준_가상.md", version="2026-11-25 (가상 문서)", source="가상"),
    dict(doc="매수청구", title="투팍 그룹 주식매수청구 대응 기준", kind="내부규정", grade=1,
         md="투팍그룹_주식매수청구대응기준_가상.md", version="2026-11-30 (가상 문서)", source="가상"),
    dict(doc="유상증자", title="투팍 그룹 유상증자 발행가액 심의 기준", kind="내부규정", grade=1,
         md="투팍그룹_유상증자발행가액심의기준_가상.md", version="2026-11-30 (가상 문서)", source="가상"),
]
CIRC = "".join(map(chr, [*range(0x2460, 0x2474), *range(0x3251, 0x3260), *range(0x32B1, 0x32C0)]))   # ①~㊿
P = re.compile(r'<p\b[^>]*\bclass="([^"]*)"[^>]*>(.*?)</p>', re.S)
LABEL = re.compile(r'^(제[\d-]+조(?:의\d+)?)\s*(?:\((.*)\))?')
# 개정 이력 표시: <개정 2013. 8. 27.>, [본조신설 2009. 2. 3.] 같은 것. 날짜가 들어 있는 것만 지운다(<별표 5> 같은 것은 남긴다)
DATED = re.compile(r'\s*<[^<>]*\d{4}\.\s*\d{1,2}\.\s*\d{1,2}\.?[^<>]*>')
# "[제5-13조에서 이동 ...]" 같은 이동 표시만 지운다. "외화[제301조...의 통화로 한정한다]" 같은 본문 대괄호는 남긴다
NOTE = re.compile(r'\s*\[(?:본조신설|전문개정|제목개정|본조개정)[^\]]*\]|\s*\[(?:종전\s*)?제[\d-]+조(?:의\d+)?[^\]]*이동[^\]]*\]')
# 내부 규정이 법령을 가리키는 꼴. 앞 글자가 한글이면 뺀다("상법 제374조", "내부규정 제3조"는 법령 인용이 아니다)
CITE = re.compile(r'(?<![가-힣])(법|시행령|시행세칙|규정) 제([\d-]+)조(의\d+)?\s*(?:제(\d+)항)?')
SHORT = {"법": "법", "시행령": "시행령", "시행세칙": "세칙", "규정": "규정"}


def text(h):
    h = re.sub(r'<br\s*/?>', ' ', re.sub(r'(?s)<!--.*?-->', '', h))     # <br>은 띄어쓰기로 (산식이 앞 문장에 붙지 않게)
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', '', h))).strip()


def clean(s):
    return re.sub(r'[ \t]+\n', '\n', NOTE.sub('', DATED.sub('', s))).strip()


def parse_html(src):
    """[(장 경로, 조, 조 제목, [(항 번호, [줄, ...]), ...])]. 부칙이 시작되면 멈춘다."""
    level, arts, cur = {}, [], None
    for cls, inner in P.findall(src):
        if cls.startswith("pty3"):                       # 부칙
            break
        if cls == "gtit":
            t = clean(text(inner))
            m = re.match(r'제\d+(편|장|절|관)', t)
            if m:
                for k in "편장절관"["편장절관".index(m.group(1)):]:
                    level.pop(k, None)
                level[m.group(1)] = t
            continue
        if cls == "pty1_p4":                             # 조의 첫 줄: 조 번호(제목) + 첫 항 또는 본문
            label, _, rest = inner.partition("</label>")
            m = LABEL.match(text(label))
            if not m:
                continue
            cur = [" > ".join(level[k] for k in "편장절관" if k in level), m.group(1), m.group(2) or "", []]
            arts.append(cur)
            t = text(rest)
        elif cur is None or not cls.startswith("pty1"):
            continue
        else:
            t = text(inner)
        if not t:
            continue
        head = DATED.sub('', t, count=1).lstrip()[:1] if t[0] == '<' else t[0]    # 조 제목 바로 뒤에 개정 표시가 오는 조가 있다
        if head and head in CIRC and cls in ("pty1_p4", "pty1_de2_1"):            # 새 항
            cur[3].append((CIRC.index(head) + 1, [t]))
        elif cur[3]:
            cur[3][-1][1].append(t)                       # 호·목은 그 항에 붙인다
        else:
            cur[3].append((0, [t]))
    return arts


def parse_md(src):
    """내부 규정: '## 제N장', '### 제N조(제목)', 항은 ①로 시작하는 줄, 부록은 통째로 한 조각."""
    chap, arts, cur = "", [], None
    for line in src.split("\n"):
        s = line.strip()
        if not s or s.startswith(("# ", "> ")):
            continue
        if s.startswith("## "):
            chap, cur = s[3:], None
            if chap.startswith("부록"):
                no, _, name = chap.partition(". ")
                cur = [chap, no.replace(" ", ""), name, [(0, [])]]
                arts.append(cur)
            continue
        m = LABEL.match(s[4:]) if s.startswith("### ") else None
        if m:
            cur = [chap, m.group(1), m.group(2) or "", []]
            arts.append(cur)
        elif cur is None:
            continue
        elif s[0] in CIRC:
            cur[3].append((CIRC.index(s[0]) + 1, [s]))
        elif cur[3]:
            cur[3][-1][1].append(s)
        else:
            cur[3].append((0, [s]))
    return arts


def build():
    chunks = []
    for d in DOCS:
        if "raw" in d:
            arts = parse_html(gzip.open(HERE / d["raw"], "rt", encoding="utf-8").read())
        else:
            src = (HERE / d["md"]).read_text(encoding="utf-8")
            assert src.startswith(f"# {d['title']}\n"), (d["md"], src.split("\n")[0])
            arts = parse_md(src)
        for path, art, title, paras in arts:
            for no, lines in paras:
                body = "\n".join(lines)
                c = clean(body)
                if not c.lstrip(CIRC + " ") or c.lstrip(CIRC + " ") == "삭제":      # 삭제된 조·항은 넣지 않는다
                    continue
                chunks.append({"id": f"{d['doc']}/{art}/{no}", "doc": d["doc"], "path": path, "article": art,
                               "title": title, "para": no, "ord": len(chunks), "body": body, "clean": c, "refs": []})
    ids = [c["id"] for c in chunks]
    assert len(ids) == len(set(ids)), [i for i in ids if ids.count(i) > 1][:5]
    inner = {d["doc"] for d in DOCS if d["kind"] == "내부규정"}
    for c in chunks:                                     # 내부 규정이 번호로 가리킨 법령 조항을 조각 번호로 바꿔 둔다
        if c["doc"] not in inner:
            continue
        for name, num, sub, para in CITE.findall(c["clean"]):
            key = f"{SHORT[name]}/제{num}조{sub}/"
            hit = [key + para] if para else [i for i in ids if i.startswith(key)]
            assert hit and all(i in ids for i in hit), (c["id"], name, num, sub, para)
            c["refs"] += [i for i in hit if i not in c["refs"]]
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", help="이 글자로 시작하는 조각을 출력")
    a = ap.parse_args()
    chunks = build()
    if a.show:
        for c in chunks:
            if c["id"].startswith(a.show):
                print(f"[{c['id']}] {c['path']} | {c['article']}({c['title']}) | 인용 {c['refs']}\n{c['clean']}\n")
        return
    with (HERE / "chunks.jsonl").open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    for d in DOCS:
        mine = [c for c in chunks if c["doc"] == d["doc"]]
        n = sorted(len(c["clean"]) for c in mine)
        refs = sorted({r for c in mine for r in c["refs"]})
        print(f"{d['doc']:4s} 조 {len({c['article'] for c in mine}):4d}개  조각 {len(mine):5d}개  "
              f"글자 {sum(n):8,d}  조각 길이 중앙 {n[len(n) // 2]:4d} 최대 {n[-1]:5d}"
              + (f"  가리킨 법령 조각 {len(refs)}개: {refs}" if d["kind"] == "내부규정" else ""))
    print(f"합계 조각 {len(chunks)}개")


if __name__ == "__main__":
    main()
