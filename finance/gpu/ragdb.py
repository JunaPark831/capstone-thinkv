"""금융 RAG: pgvector에 조각을 넣고(build), 메모에 맞는 조항을 꺼낸다(retrieve).

  python finance/gpu/ragdb.py build          # finance/rag/chunks.jsonl을 임베딩해 DB에 넣는다 (그 임베딩의 표만 지우고 새로 만든다)
  python finance/gpu/ragdb.py eval           # 메모마다 검색 결과를 본다: 규정집을 맞게 골랐는지, 필요한 조각이 다 들어왔는지
  python finance/gpu/ragdb.py show medium1   # 메모 하나의 프롬프트(법령·규정 부분)를 출력

DB 주소는 환경 변수 FINANCE_DSN으로 바꾼다. 기본값은 Mac이면 Docker 컨테이너(thinkv-finance-pgvector, 127.0.0.1:5434),
그 밖(GPU 서버, 보드)이면 setup_db.sh가 깐 Postgres(127.0.0.1:5432)다. Mac의 5432는 다른 프로젝트의 DB가 쓴다.
임베딩 모델은 환경 변수 FINANCE_EMB로 고른다: kure(기본) 또는 e5. 모델마다 DB 안의 자기 칸(schema)에 따로 들어가므로
두 벌을 나란히 두고 비교한다(2026-11-25 사용자 결정: 둘 다 두고, 보드에 올릴 때 성능을 보고 고른다).
  FINANCE_EMB=e5 python finance/gpu/ragdb.py build && FINANCE_EMB=e5 python finance/gpu/ragdb.py eval

검색 방식 (2026-11-25 사용자 결정)
  ① 메모와 가장 가까운 내부 규정집을 유사도로 고르고(과업마다 한 권이다), 그 규정집을 통째로 넣는다
  ② 규정집이 번호로 가리킨 법령 조항(chunks.refs)을 정확히 꺼낸다
  ③ 유사도 상위 3개 법령 조각을 보충한다
측정 근거: 규정집 안에서 조항을 유사도로 고르면 대부분을 가져오고도 필요한 조항이 빠졌다 (finance/docs/finance_rag_design.md 3.5절).
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import psycopg

HERE = Path(__file__).resolve().parent
RAG = HERE.parent / "rag"
DSN = os.environ.get("FINANCE_DSN", f"postgresql://postgres:finance@127.0.0.1:{5434 if sys.platform == 'darwin' else 5432}/finance")
MODELS = {  # 임베딩 이름 -> (저장소, 풀링, 질문 앞말, 문서 앞말, 한 번에 넣는 최대 토큰). 더 긴 조각은 앞부분만 임베딩한다
    "kure": ("nlpai-lab/KURE-v1", "cls", "", "", 2048),                              # 568M, 1024차원, 메모리 2.1GB
    "e5": ("intfloat/multilingual-e5-small", "mean", "query: ", "passage: ", 512),   # 118M, 384차원, 메모리 0.4GB
}
EMB = os.environ.get("FINANCE_EMB", "kure")
assert EMB in MODELS, f"FINANCE_EMB는 {list(MODELS)} 가운데 하나여야 한다: {EMB}"


class Embedder:
    """글 → 길이 1로 맞춘 벡터. 질문과 문서의 앞말이 다른 모델이 있어 query로 구분한다."""

    def __init__(self, name=EMB):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.name = torch, name
        self.repo, self.pool, self.q_prefix, self.d_prefix, self.max_tok = MODELS[name]
        self.dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(self.repo)
        self.model = AutoModel.from_pretrained(self.repo).eval().to(self.dev)
        self.gb = sum(p.numel() * p.element_size() for p in self.model.parameters()) / 2**30

    def __call__(self, texts, query=False, batch=16):
        torch, out = self.torch, [None] * len(texts)
        texts = [(self.q_prefix if query else self.d_prefix) + t for t in texts]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))        # 길이순으로 묶어 채우는 자리를 줄인다
        with torch.no_grad():
            for s in range(0, len(order), batch):
                idx = order[s:s + batch]
                b = self.tok([texts[i] for i in idx], padding=True, truncation=True, max_length=self.max_tok, return_tensors="pt").to(self.dev)
                h = self.model(**b).last_hidden_state.float()
                if self.pool == "cls":
                    v = h[:, 0]
                else:                                                          # 채운 자리를 뺀 평균
                    m = b["attention_mask"].unsqueeze(-1).float()
                    v = (h * m).sum(1) / m.sum(1)
                for i, x in zip(idx, torch.nn.functional.normalize(v, dim=-1).cpu().tolist()):
                    out[i] = x
        return out


def vec(v):
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def connect():
    """고른 임베딩의 칸을 먼저 보게 연결한다. vector 타입과 연산자는 public에 있다."""
    return psycopg.connect(DSN, autocommit=True, options=f"-c search_path={EMB},public")


def sha():
    """지금의 조각 파일(chunks.jsonl)의 지문. 파일이 없으면(DB만 옮겨 온 기기) None."""
    f = RAG / "chunks.jsonl"
    return hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None


INFO = {}                                            # built()가 한 번 확인한 결과


def built(conn):
    """고른 임베딩으로 만든 표의 정보(모델, 차원, 조각 수, 조각 파일의 지문). 표가 없거나 지금의 조각 파일로 만든 것이
    아니면 만드는 법을 알려 주고 멈춘다 (규정을 고치고 DB를 다시 만들지 않으면 옛 규정으로 프롬프트가 조립된다)."""
    if not INFO:
        again = f"FINANCE_EMB={EMB} python finance/gpu/ragdb.py build"
        try:
            INFO.update(conn.execute(f"SELECT key, value FROM {EMB}.meta").fetchall())
        except (psycopg.errors.UndefinedTable, psycopg.errors.InvalidSchemaName):
            sys.exit(f"DB에 '{EMB}' 임베딩으로 만든 표가 없다. 먼저:  {again}")
        if sha() not in (None, INFO["sha"]):
            sys.exit(f"DB의 {EMB} 칸은 지금의 finance/rag/chunks.jsonl로 만든 것이 아니다. 다시:  {again}")
    return INFO


def build():
    sys.path.insert(0, str(RAG))
    from build_chunks import DOCS
    chunks = [json.loads(line) for line in (RAG / "chunks.jsonl").open(encoding="utf-8")]
    title = {d["doc"]: d["title"] for d in DOCS}
    embed = Embedder()
    t = time.time()
    E = embed([f"{title[c['doc']]} {c['path']}\n{c['article']}({c['title']})\n{c['clean']}" for c in chunks])
    sec = time.time() - t
    T = EMB                                          # 표는 이 임베딩의 칸에 만든다. 다른 임베딩의 표는 건드리지 않는다
    with connect() as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector SCHEMA public")
        conn.execute(f"CREATE SCHEMA IF NOT EXISTS {T}")
        conn.execute(f"DROP TABLE IF EXISTS {T}.chunks, {T}.documents, {T}.meta")
        conn.execute(f"""CREATE TABLE {T}.documents (doc text PRIMARY KEY, title text NOT NULL, kind text NOT NULL,
                         grade int NOT NULL, version text NOT NULL, source text NOT NULL)""")      # grade: 0 공개, 1 대외비
        conn.execute(f"""CREATE TABLE {T}.chunks (id text PRIMARY KEY, doc text NOT NULL REFERENCES {T}.documents,
                         path text NOT NULL, article text NOT NULL, title text NOT NULL, para int NOT NULL,
                         ord int NOT NULL UNIQUE, body text NOT NULL, clean text NOT NULL, refs text[] NOT NULL,
                         embedding vector({len(E[0])}) NOT NULL)""")
        conn.execute(f"CREATE TABLE {T}.meta (key text PRIMARY KEY, value text NOT NULL)")
        with conn.cursor() as cur:
            cur.executemany(f"INSERT INTO {T}.documents VALUES (%s, %s, %s, %s, %s, %s)",
                            [(d["doc"], d["title"], d["kind"], d["grade"], d["version"], d["source"]) for d in DOCS])
            cur.executemany(f"INSERT INTO {T}.chunks VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)",
                            [(c["id"], c["doc"], c["path"], c["article"], c["title"], c["para"], c["ord"], c["body"],
                              c["clean"], c["refs"], vec(e)) for c, e in zip(chunks, E)])
            cur.executemany(f"INSERT INTO {T}.meta VALUES (%s, %s)",
                            [("model", embed.repo), ("dim", str(len(E[0]))), ("chunks", str(len(chunks))), ("sha", sha())])
        n = conn.execute(f"SELECT doc, count(*) FROM {T}.chunks GROUP BY doc ORDER BY min(ord)").fetchall()
    print(f"DB의 {T} 칸에 조각 {len(chunks)}개를 넣었다 ({embed.repo}, {len(E[0])}차원, 모델 {embed.gb:.2f}GB, {embed.dev}에서 {sec:.0f}초). "
          f"문서별: {dict(n)}")


def retrieve(conn, embed, memo, question=None, grade=1, extra=3):
    """메모(문단은 빈 줄로 나뉜다)로 조각을 꺼낸다. question은 법령 보충에만 쓴다(규정집은 메모만 보고 고른다 —
    어느 과업인지 정해져야 질문이 정해지기 때문이다). grade: 볼 수 있는 보안 등급의 상한 (0 공개, 1 대외비).
    돌려주는 것: {"book": 고른 규정집, "scores": 규정집별 점수, "cited": 인용으로 꺼낸 조각 번호,
                 "similar": 유사도로 보충한 조각 번호, "chunks": 문서 순서대로의 조각}"""
    model = built(conn)["model"]
    assert model == embed.repo, f"DB의 {EMB} 칸은 {model}로 만들었는데 질문은 {embed.repo}로 임베딩하려 한다"
    paras = [p for p in memo.split("\n\n") if p.strip()]
    Q = [vec(q) for q in embed(paras + ([question] if question else []), query=True)]
    score, near = {}, {}
    for k, q in enumerate(Q):
        if k < len(paras):                                                               # ① 규정집 고르기: 메모 문단만
            for doc, s in conn.execute("""SELECT c.doc, max(1 - (c.embedding <=> %s::vector)) FROM chunks c JOIN documents d USING (doc)
                                          WHERE d.kind = '내부규정' AND d.grade <= %s GROUP BY c.doc""", (q, grade)):
                score[doc] = score.get(doc, 0.0) + s / len(paras)                        # 문단마다 가장 가까운 조각의 유사도, 그 평균
        for i, dist in conn.execute("""SELECT c.id, c.embedding <=> %s::vector AS dist FROM chunks c JOIN documents d USING (doc)
                                       WHERE d.kind <> '내부규정' AND d.grade <= %s ORDER BY dist LIMIT 20""", (q, grade)):
            near[i] = min(near.get(i, 9.0), dist)                                        # ③ 법령 유사도 후보
    assert score, "이 보안 등급으로 볼 수 있는 내부 규정집이 없다"
    book = max(score, key=score.get)
    cited = sorted({r for (refs,) in conn.execute("SELECT refs FROM chunks WHERE doc = %s", (book,)) for r in refs})   # ② 인용 조항
    similar = [i for i in sorted(near, key=near.get) if i not in cited][:extra]
    rows = conn.execute("""SELECT c.id, d.kind, d.title, c.path, c.article, c.title, c.clean FROM chunks c JOIN documents d USING (doc)
                           WHERE (c.doc = %s OR c.id = ANY(%s)) AND d.grade <= %s ORDER BY c.ord""", (book, cited + similar, grade)).fetchall()
    keys = ("id", "kind", "doc_title", "path", "article", "title", "clean")
    return {"book": book, "scores": {k: round(v, 4) for k, v in sorted(score.items(), key=lambda x: -x[1])},
            "cited": cited, "similar": similar, "chunks": [dict(zip(keys, r)) for r in rows]}


def render(chunks):
    """조각을 프롬프트에 넣을 글로. 문서가 바뀌면 문서 이름, 조가 바뀌면 조 제목을 한 번씩 적는다."""
    out, doc, path, art = [], None, None, None
    for c in chunks:
        inner = c["kind"] == "내부규정"
        if c["doc_title"] != doc:
            doc, path, art = c["doc_title"], None, None
            out.append(f"\n[{'내부 규정' if inner else '법령'}] {doc}")
        if inner and c["path"] != path:                   # 내부 규정은 통째로 들어가므로 장 제목도 적는다
            path = c["path"]
            out.append(f"\n{path}")
        if (c["path"], c["article"]) != art and not c["article"].startswith("부록"):
            out.append(f"{c['article']}({c['title']})")
        art = (c["path"], c["article"])
        out.append(c["clean"])
    return "\n".join(out).strip()


def load_memos():
    """검색을 확인할 메모 전부: [(번호, 맞는 규정집, 메모, 질문, 문제 또는 None)].
    합병 심의 문제(cases.json)와, 다른 과업의 예시 메모(other_memos.json — 규정집을 맞게 고르는지만 본다)."""
    sys.path.insert(0, str(HERE))
    import pilot
    memos = [(c["id"], "합병심의", c["memo"], pilot.ASK, c) for c in pilot.load_cases()]
    other = HERE / "other_memos.json"
    if other.exists():
        memos += [(m["id"], m["book"], m["memo"], None, None) for m in json.loads(other.read_text(encoding="utf-8"))]
    return memos


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "eval"
    if cmd == "build":
        return build()
    memos = load_memos()
    import pilot
    embed = Embedder()
    embed(["준비"], query=True)                           # 첫 호출의 준비 시간을 재는 데서 뺀다
    with connect() as conn:
        info = built(conn)
        allid = [r[0] for r in conn.execute("SELECT id FROM chunks ORDER BY ord")]
        if cmd != "show":
            print(f"DB의 {EMB} 칸: 조각 {info['chunks']}개, 임베딩 {info['model']} ({info['dim']}차원, 모델 {embed.gb:.2f}GB, {embed.dev})")
        right = sec = 0
        for mid, want, memo, question, case in memos:
            if cmd == "show" and mid != sys.argv[2]:
                continue
            t = time.time()
            r = retrieve(conn, embed, memo, question)
            sec += time.time() - t
            text = render(r["chunks"])
            if cmd == "show":
                print(text)
                continue
            right += r["book"] == want
            line = (f"\n== {mid}: 규정집 '{r['book']}'{'' if r['book'] == want else f' ← 틀림(맞는 것: {want})'} 점수 {r['scores']}"
                    f" + 인용 법령 {len(r['cited'])}개 + 유사도 보충 {len(r['similar'])}개 = {len(r['chunks'])}조각, {len(text):,}자.")
            if case:
                got = {x["id"] for x in r["chunks"]}
                need = {i for u in pilot.solve(case)["근거"] for i in allid if i == u or i.startswith(u + "/")}   # 필요한 조는 그 조의 모든 항
                line += f" 필요한 조각 {len(need)}개 중 {len(need & got)}개 들어옴" + (f"\n   빠진 것: {sorted(need - got)}" if need - got else "")
            print(line)
            print(f"   유사도로 보충된 것: {[(x['id'], x['title']) for x in r['chunks'] if x['id'] in r['similar']]}")
        if cmd != "show":
            print(f"\n규정집 고르기: {len(memos)}건 중 {right}건 맞음. 검색 한 건(질문 임베딩 + DB 조회) 평균 {sec / len(memos):.2f}초")


if __name__ == "__main__":
    main()
