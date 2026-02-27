-
# 0) Goals & guardrails (locked)
- **Persona:** senior Medicaid auditor/program manager.
- **Done criteria:** (a) ≥90% answers include ≥2 supporting citations; (b) Recall@5 ≥80% on gold set; (c) p95 ≤ 6s search→answer (local tests).
- **Scope (v1):** PDFs only; no PHI handling beyond display masking; no agents/KG.

---

# 1) Architecture (one Python service now; React Frontend)
- **Python (FastAPI)** = ingestion, search, chat (SSE), metrics, feedback.
- **React/Vite** = chat UI, facets, citation drawer, page highlight.
- **Postgres + pgvector + pg_trgm** = metadata, vectors, lexical search, metrics.
- **Storage:** keep original PDFs on disk (or S3 later), but never serve raw paths directly; serve via API w/ auth if needed.

```
React → FastAPI (/api/search, /api/chat[SSE], /api/chunk, /api/report/*)
         ↳ Postgres (pgvector + pg_trgm)
         ↳ File store (/data/pdfs/*)
```

---

# 2) Environment & deps

```bash
# Python 3.10+
pip install fastapi uvicorn[standard] pydantic-settings pydantic==2.* \
            psycopg[binary] sqlalchemy pgvector==0.2.* \
            python-multipart tenacity orjson \
            faiss-cpu # optional local, but we’ll standardize on pgvector
pip install pymupdf docling camelot-py[cv] # table extraction
pip install litellm # model routing: gpt-5-mini, gemini-2.5-flash
```

`.env` (example):
```
DATABASE_URL=postgresql+psycopg://user:pass@localhost:5432/medicaidrag
EMBEDDING_MODEL=text-embedding-3-small
PRIMARY_MODEL=gpt-5-mini
FALLBACK_MODEL=gemini-2.5-flash
INDEX_VERSION=1
CHUNKING_VERSION=1
EMBEDDING_VERSION=1
```

---

# 3) Database schema (Postgres + pgvector)

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- Reports (one per PDF content hash)
ALTER TABLE reports ADD COLUMN IF NOT EXISTS content_sha256 TEXT UNIQUE;
ALTER TABLE reports ADD COLUMN IF NOT EXISTS pages INT;

-- Sections (outline; optional for v1 but recommended)
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE sections (
  section_id   TEXT PRIMARY KEY,
  report_pk    BIGINT REFERENCES reports(report_pk) ON DELETE CASCADE,
  section_path TEXT NOT NULL,          -- "2.1.3" or "1" if per-page fallback
  heading_text TEXT,
  page_start   INT,
  page_end     INT
);

CREATE TABLE blocks (
  block_id     TEXT PRIMARY KEY,
  report_pk    BIGINT REFERENCES reports(report_pk) ON DELETE CASCADE,
  section_id   TEXT REFERENCES sections(section_id),
  block_index  INT,
  block_type   TEXT CHECK (block_type IN ('para','table','figure')),
  page         INT,
  bbox         TEXT,                   -- "x1,y1,x2,y2" (nullable)
  char_start   INT,                    -- offset within block.text
  char_end     INT,
  text         TEXT,
  table_html   TEXT,
  table_csv    TEXT
);

CREATE TABLE chunks (
  chunk_id          TEXT PRIMARY KEY,
  report_pk         BIGINT REFERENCES reports(report_pk) ON DELETE CASCADE,
  block_id          TEXT REFERENCES blocks(block_id),
  section_id        TEXT REFERENCES sections(section_id),
  page              INT,
  text              TEXT NOT NULL,
  is_table          BOOLEAN DEFAULT FALSE,
  chunking_version  INT DEFAULT 1,
  embedding_model   TEXT NOT NULL,
  embedding_version INT DEFAULT 1,
  index_version     INT DEFAULT 1,
  embedding         VECTOR(1536)       -- adjust to your embedding model
);

CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX ON chunks USING gin (text gin_trgm_ops);
CREATE INDEX ON blocks USING gin (text gin_trgm_ops);

CREATE TABLE entity_anchors (
  entity_type     TEXT CHECK (entity_type IN ('finding','recommendation','objective')) NOT NULL,
  entity_id       TEXT NOT NULL,       -- PK from your existing tables
  report_pk       BIGINT NOT NULL REFERENCES reports(report_pk) ON DELETE CASCADE,
  block_id        TEXT REFERENCES blocks(block_id),
  chunk_id        TEXT REFERENCES chunks(chunk_id),
  page            INT,
  anchor_text     TEXT,
  match_confidence REAL,               -- 0..1  
  match_method    TEXT,                -- 'exact','lexical','fuzzy'
  PRIMARY KEY (entity_type, entity_id)
);

-- Vector ANN (HNSW recommended)
CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops);

-- Retrieval logs (for eval/observability)
CREATE TABLE retri  eval_results (
  retrieval_id    UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  query_text      TEXT,
  filters         JSONB,
  candidate_ids   TEXT[],
  reranked_ids    TEXT[],
  topk            INT,
  vector_ms       INT,
  lexical_ms      INT,
  rerank_ms       INT,
  created_at      TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE chat_feedback (
  id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  retrieval_id UUID,
  rating TEXT CHECK (rating IN ('up','down')),
  notes TEXT,
  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE rag_config (
  id INT PRIMARY KEY CHECK (id=1),
  index_version INT,
  chunking_version INT,
  embedding_version INT
);
INSERT INTO rag_config (id,index_version,chunking_version,embedding_version)
VALUES (1,1,1,1) ON CONFLICT (id) DO NOTHING;
```

---

# 4) Ingestion pipeline (Python)

## 4.1 File hashing & idempotency

```python
# app/ingest/hashing.py
import hashlib, io, os
def sha256_bytes(b: bytes)->str: return hashlib.sha256(b).hexdigest()
def sha256_file(path:str)->str:
    h=hashlib.sha256(); 
    with open(path,'rb') as f:
        for ch in iter(lambda:f.read(1<<20), b''): h.update(ch)
    return h.hexdigest()

def report_id_from_content_hash(h:str)->str: return h[:16]
```

## 4.2 Parsing (Docling + PyMuPDF enrichment + tables)

```python
# app/ingest/parse.py
import fitz  # PyMuPDF
from docling.document_converter import DocumentConverter
import camelot

def parse_pdf(path: str):
    # 1) Structural parse (Docling → sections/paras)
    dl = DocumentConverter().convert(path)  # returns DoclingDocument
    # 2) Enrich with hyperlinks & page coords using PyMuPDF
    doc = fitz.open(path)
    link_map = {}  # {(page, char_range): url}
    for pnum in range(doc.page_count):
        p = doc[pnum]
        for l in p.get_links():  # urls, rectangles
            if l.get("uri"):
                link_map.setdefault(pnum+1, []).append({"rect": l["from"], "url": l["uri"]})
    # 3) Table extraction (best effort for vector PDFs)
    tables = camelot.read_pdf(path, flavor="stream", pages="all")  # fallback to 'lattice' if ruled
    return dl, link_map, tables
```

> Tip: for scanned PDFs, log and skip table extraction in v1; add OCR later if needed.

## 4.3 Structure → DB (sections, blocks)

```python
# app/ingest/structure.py
from typing import List, Dict
from app.db import Session  # your SQLAlchemy session helpers

def upsert_report_and_structure(db: Session, dl_doc, link_map, tables, meta):
    # meta contains {title,state,program,publisher,year,source_url,file_sha256,content_sha256}
    report_id = report_id_from_content_hash(meta["content_sha256"])
    # 1) upsert reports row (idempotent on report_id)
    # 2) write sections based on dl_doc.outline (if available)
    # 3) walk blocks: paragraphs & tables
    #    - compute bbox/char offsets if available; else store page only
    #    - attach table_html/csv for tables; mark block_type='table'
    # Return report_id
```

Goal: Upsert chunks against an existing report_pk—do not create duplicate reports.
```python
# app/ingest/link_reports.py
from sqlalchemy import select
from app.db import Session
from .hashing import sha256_file, sha256_bytes, report_id_from_content_hash

def get_or_link_report_pk(db: Session, *, raw_pdf: bytes, source_url: str|None):
    file_sha = sha256_bytes(raw_pdf)
    text = extract_plain_text_for_hash(raw_pdf)  # docling or pymupdf baseline
    content_sha = sha256_bytes(text.encode("utf-8"))

    # Try to find existing report row first
    row = db.execute(
        select(Reports.report_pk).where(
            (Reports.content_sha256==content_sha) |
            (Reports.file_sha256==file_sha) |
            (Reports.source_url==source_url)
        ).limit(1)
    ).first()

    if row:
        report_pk = row[0]
        # update columns if missing
        db.execute(
          Reports.__table__.update().where(Reports.report_pk==report_pk)
          .values(content_sha256=content_sha, file_sha256=file_sha)
        )
        return report_pk, file_sha, content_sha

    # If truly new (rare for your seeds), insert a new reports row
    # Prefer using your existing creation path; minimally:
    report_pk = db.execute(Reports.__table__.insert().values(
        content_sha256=content_sha, file_sha256=file_sha,
        pages=detect_pages(raw_pdf), source_url=source_url
    ).returning(Reports.report_pk)).scalar_one()
    return report_pk, file_sha, content_sha

## 4.4 Chunking (section-aware; multi-granularity optional later)
```

```python
# app/ingest/chunk.py
from textwrap import wrap

def iter_chunks(text: str, tokens_per_chunk=400, overlap=100):
    # naive tokenization by spaces; replace with tiktoken for precision
    toks = text.split()
    step = tokens_per_chunk - overlap
    for i in range(0, max(1, len(toks)), step):
        yield " ".join(toks[i:i+tokens_per_chunk])

def make_chunks_for_block(block, cfg):
    for i, ch in enumerate(iter_chunks(block.text, cfg.size, cfg.overlap)):
        chunk_id = f"{block.block_id}:{i:03d}"
        yield {
          "chunk_id": chunk_id, "report_id": block.report_id,
          "block_id": block.block_id, "section_id": block.section_id,
          "page": block.page, "text": ch, "is_table": block.block_type=='table'
        }
```

## 4.5 Embedding & write to DB (pgvector)

```python
# app/ingest/embed.py
from litellm import embedding  # routes to OpenAI etc.
import numpy as np

EMBED_MODEL = os.getenv("EMBEDDING_MODEL","text-embedding-3-small")

def get_embedding(text: str)->list[float]:
    # minimal retry logic could be added
    out = embedding(model=EMBED_MODEL, input=text)
    return out.data[0].embedding

def upsert_chunks_with_embeddings(db, chunk_rows):
    # INSERT ... ON CONFLICT (chunk_id) DO UPDATE
    # embedding is stored as python list → pgvector
    pass
```

**CLI:** `python -m app.cli.ingest path/to/seed/*.pdf`

New background task that links existing extracted entities to precise chunks/pages in the same report.

```python
# app/jobs/anchor_entities.py
from rapidfuzz import process, fuzz

def anchor_entities_for_report(db, report_pk: int):
    entities = db.fetch_entities(report_pk)  # findings/recs/objectives from your tables
    blocks = db.fetch_blocks(report_pk)      # {block_id, text, page}
    corpus = {b.block_id: (b.text or "", b.page) for b in blocks}
    keys, vals = list(corpus.keys()), [v[0] for v in corpus.values()]

    for e in entities:
        anchor = e.title or (e.summary or e.text)[:300]
        if not anchor: continue
        best = process.extractOne(anchor, vals, scorer=fuzz.token_set_ratio)
        if not best: continue
        matched_text, score = best[0], best[1]
        block_id = keys[vals.index(matched_text)]
        page = corpus[block_id][1]
        chunk = db.fetch_best_chunk_under_block(block_id, anchor)  # optional
        db.upsert_entity_anchor(
          entity_type=e.type, entity_id=e.id, report_pk=report_pk,
          block_id=block_id, chunk_id=(chunk.chunk_id if chunk else None),
          page=page, anchor_text=matched_text, match_confidence=score/100.0,
          match_method='fuzzy'
        )
```

---

# 5) Retrieval (hybrid) + rerank

## 5.1 Query rewrite (optional acronym expansion)

```python
ACRONYMS = {"MCO":"managed care organization","FFS":"fee-for-service","1115":"Section 1115 waiver","STAR Kids":"STAR Kids"}
def expand_query(q:str)->str:
    for k,v in ACRONYMS.items():
        if k.lower() in q.lower(): q += f" ({v})"
    return q
```

## 5.2 Hybrid candidate generation (SQL)

```python
# app/rag/search.py
from sqlalchemy import text as sql

def hybrid_candidates(db, q: str, filters: dict, k_vec=50, k_lex=50):
    # 1) lexical via pg_trgm (fast prefix/citations/ids)
    lex_sql = """
      SELECT c.chunk_id, c.report_pk, c.page, c.text, similarity(c.text, :q) AS score
        FROM chunks c
        JOIN reports r ON r.report_pk = c.report_pk
        WHERE (:states IS NULL OR r.state = ANY(:states))
        AND (:years  IS NULL OR r.year  = ANY(:years))
        AND (:programs IS NULL OR r.program = ANY(:programs))
        ORDER BY c.text <-> :q
        LIMIT :klex;"""
    # 2) vector ANN via pgvector cosine distance
    vec_sql = """
      WITH qv AS (SELECT :q AS q)
      SELECT c.chunk_id, c.report_id, c.page, c.text, 1 - (c.embedding <=> ai_embedding(:q)) AS score
      FROM chunks c, qv
      WHERE (:state IS NULL OR c.report_id IN (SELECT report_id FROM reports WHERE state = ANY(:state)))
        AND (:year IS NULL OR c.report_id IN (SELECT report_id FROM reports WHERE year = ANY(:year)))
      ORDER BY c.embedding <=> ai_embedding(:q)
      LIMIT :kvec;"""
    # Note: ai_embedding(:q) is a placeholder; you’ll precompute query vector in Python, pass as :qvec using '::vector'
```

(Implementation detail: pre-embed the query in Python and pass it as a vector param; union the two candidate sets in Python, dedupe by `chunk_id`.)

## 5.3 Cross-encoder rerank (optional but recommended)
- Use a local reranker (e.g., BGE reranker via `sentence-transformers`) to rerank top 200 → 20.

```python
# app/rag/rerank.py
from sentence_transformers import CrossEncoder
reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")  # loads once

def rerank(query: str, candidates: list[dict], topn=20):
    pairs = [(query, c["text"]) for c in candidates]
    scores = reranker.predict(pairs).tolist()
    for c,s in zip(candidates, scores): c["rerank_score"]=s
    return sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)[:topn]
```

---

# 6) Answer generation (grounded, with fallback)

## 6.1 Prompting (paper-qa style)

```python
SYSTEM = "You are a careful Medicaid audit assistant. Answer ONLY from the provided excerpts; if unsure, say you don't know. Cite the sources."
USER_TMPL = """Question: {q}
Use these excerpts:
{excerpts}
Rules: quote sparingly; give page-specific citations like [TX-2022 p.17 §2.1].
"""

def format_excerpts(docs):
    # compact: title | state | year | page | snippet
    lines=[]
    for d in docs:
        lines.append(f"[{d['report_id']} p.{d['page']}] {d['text'][:500]}")
    return "\n".join(lines)
```

## 6.2 Model call with fallback (gpt-5-mini → gemini-2.5-flash)

```python
# app/rag/generate.py
from litellm import completion
from tenacity import retry, stop_after_attempt, wait_exponential

PRIMARY = os.getenv("PRIMARY_MODEL","gpt-5-mini")
FALLBACK = os.getenv("FALLBACK_MODEL","gemini-2.5-flash")

@retry(stop=stop_after_attempt(2), wait=wait_exponential(min=0.2, max=2))
def call_model(model, messages, stream=False):
    return completion(model=model, messages=messages, stream=stream)

def answer_with_fallback(q:str, top_docs:list, stream:bool=False):
    messages=[{"role":"system", "content":SYSTEM},
              {"role":"user", "content":USER_TMPL.format(q=q, excerpts=format_excerpts(top_docs))}]
    try:
        return call_model(PRIMARY, messages, stream), PRIMARY
    except Exception:
        return call_model(FALLBACK, messages, stream), FALLBACK
```

---

# 7) FastAPI endpoints

## 7.1 `/api/search` (POST)

```python
# app/api/search.py
from fastapi import APIRouter
from pydantic import BaseModel, Field
router = APIRouter()

class SearchReq(BaseModel):
    query: str
    filters: dict = Field(default_factory=dict)
    k: int = 20

@router.post("/api/search")
def search(req: SearchReq):
    q = expand_query(req.query)
    cand = hybrid_candidates(db, q, req.filters, k_vec=50, k_lex=50)
    ranked = rerank(q, cand, topn=req.k)
    return {"results": [
        {"chunk_id":c["chunk_id"], "score":c.get("rerank_score",c["score"]),
         "snippet":c["text"][:400], "report_id":c["report_id"],
         "page":c["page"]}
        for c in ranked
    ]}
```

## 7.2 `/api/chat` (SSE streaming)

```python
# app/api/chat.py
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

class ChatReq(BaseModel):
    messages: list[dict]  # {role, content}; last one is user
    filters: dict | None = None
    top_k: int = 20

@router.post("/api/chat")
async def chat(req: ChatReq):
    user_q = req.messages[-1]["content"]
    q = expand_query(user_q)
    cand = hybrid_candidates(db, q, req.filters or {}, 50, 50)
    top_docs = rerank(q, cand, topn=req.top_k)

    def event_stream():
        comp, model_used = answer_with_fallback(q, top_docs, stream=True)
        yield f"event:model\ndata:{model_used}\n\n"
        full = []
        for tok in comp:                # litellm stream iterator
            delta = tok.choices[0].delta.get("content","")
            if delta:
                full.append(delta); yield f"data:{delta}\n\n"
        yield f"event:citations\ndata:{[d['chunk_id'] for d in top_docs]}\n\n"
        yield f"event:final\ndata:{''.join(full)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
```

## 7.3 `/api/chunk/:id` and thumbnails

```python
# app/api/doc.py
@router.get("/api/chunk/{chunk_id}")
def get_chunk(chunk_id: str):
    # return text, report metadata, page, bbox if available
    pass

@router.get("/api/report/{report_id}/page-thumb/{page}")
def page_thumb(report_id: str, page: int):
    # open PDF via PyMuPDF, render small PNG; return image
    pass
```

## 7.4 `/api/feedback` (POST)

```python
class FeedbackReq(BaseModel):
    retrieval_id: str
    rating: str  # 'up' | 'down'
    notes: str | None = None
```

---

# 8) React/Vite chat UI (key pieces)

- **Header strip**: “Grounded • k=20 • Rerank:on • **Model: {model}**”
- **Message bubble** streams text; superscript citation markers `[1][2]`.
- **Citation drawer**: expandable cards w/ title | state | year | page; “Open” (thumb hover) and “View in context” (deep link `/doc/:rid?page=n#bbox=…`).
- **SSE client** (TypeScript):

```ts
// src/api/chat.ts
export function chatSSE(body: any, onToken: (t:string)=>void, onModel:(m:string)=>void, onCites:(c:any)=>void){
  const es = new EventSourcePolyfill("/api/chat", { method:"POST", body: JSON.stringify(body), headers:{ "Content-Type":"application/json"} });
  es.addEventListener("model", e => onModel((e as MessageEvent).data));
  es.addEventListener("citations", e => onCites(JSON.parse((e as MessageEvent).data)));
  es.onmessage = e => onToken(e.data);
  es.onerror = () => es.close();
  return () => es.close(); // call on new prompt to cancel previous
}
```

---

# 9) Observability & ops

- **Structured logs** per request: `retrieval_id`, timings `{vector_ms, lexical_ms, rerank_ms, gen_ms}`, `model`, token counts, `cost`.
- **DB traces**: write a row in `retrieval_results` with candidate/re-ranked IDs.
- **Caching**:
  - Embedding cache keyed by `content_sha256` (file-level).
  - Query-rewrite cache keyed by `normalized(query)+filters`.
  - Rerank cache keyed by `query+candidate_ids[:200]`.
- **Workers**: RQ/Celery for ingestion; failed files → DLQ table; exponential backoff.

---

# 10) Evaluation harness (Phase-3 ready)

```python
# tools/eval.py
# gold = [{"q":"What did TX 2022 audit say about xyz?","answers":["..."],"must_have":["TX-2022"],"report_ids":["..."]}]
# Measure Recall@k on retrieval; LLM-as-judge for supportiveness.

def recall_at_k(q, gold_doc_ids, retrieved_ids, k=5):
    return len(set(gold_doc_ids) & set(retrieved_ids[:k])) / len(set(gold_doc_ids))
```

- Store eval runs in a table: run_id, date, metrics JSON. Fail CI if Recall@5 drops by threshold.

---

# 11) Versioning & migrations (simple, v1)

- Every `chunks` row stores `(chunking_version, embedding_model, embedding_version, index_version)`.
- **Reindex policy:** bump `INDEX_VERSION` in `rag_config`, re-ingest; new rows get `index_version=2`; mark old rows `is_active=false` at **report** level if you want to hide stale content.

---

# 12) Canonical task library (seed prompts)

1. “Summarize the **objectives & scope** of report {slug}.”
2. “List all **findings** with page cites.”
3. “List all **recommendations** with page cites.”
4. “Explain the **methodology** used in {state} {year} report.”
5. “Trace the term **STAR Kids** across {state} 2019–2024.”
6. “What did auditors say about **provider screening**? Cite pages.”
7. “Extract dollar amounts for **overpayments/recoveries** with page cites.”
8. “Find tables reporting **enrollment**; summarize the key numbers.”

> Put these as **example chips** in the empty state of the chat.

---

# 13) Milestones & tasks

**Milestone A (Week 1–2):** DB + ingestion (seed 5–10 PDFs)
- Create schema; wire sqlalchemy models.
- Write `ingest` CLI: hash → parse → structure → tables → chunks → embed → db upsert.
- Build `/api/report/*` thumbnail + `/api/chunk/:id`.

**Milestone B (Week 2–3):** Hybrid retrieval + rerank
- Implement query embed + pgvector ANN; pg_trgm lexical; union+dedupe; BGE rerank.

**Milestone C (Week 3):** Chat SSE + UI
- `/api/chat` with fallback; React EventSource; header shows **Model: gpt-5-mini** or **gemini-2.5-flash**; citation drawer.

**Milestone D (Week 4):** Eval + telemetry
- Seed 25 gold Q/A from your PDFs; compute Recall@5; add logs/metrics/feedback.

---

# 14) What “good” looks like in your UI
- **Header ribbon:** “Grounded • k=20 • Rerank:on • **Model: gpt-5-mini** (fails over to gemini-2.5-flash)”
- **Answer bubble:** prose + `[1][2][3]`.
- **Citations drawer:** cards w/ page thumbs; click = deep link to page highlight.
- **Right rail:** filters (state, program, year, doc type) that hit server-side WHERE filters.

---

# 15) Quick “gotchas” checklist
- Always store `page`, and if you have it, `bbox` + `char_start/char_end` on blocks → makes highlighting deterministic.
- Keep **content_sha256** as canonical identity; delete/disable rows on re-ingest by `report_id`.
- Don’t stream tokens to the UI until you’ve selected the top-K docs (i.e., retrieval before generation).
- Display the **model** string in the UI from the `event:model` SSE so users see fallback when it happens.

---

If you want, I can generate:
- SQLAlchemy models,
- a minimal `ingest.py` CLI,
- and a ready-to-drop `ChatPanel.tsx` stub wired to `/api/chat` (SSE) with the citation drawer and model badge.