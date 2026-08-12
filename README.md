# Acme Corp Policy RAG Agent

A retrieval-augmented conversational agent over a company policy document. It answers
strictly from the ingested text, refuses when the answer isn't there, and remembers a
conversation within a session.

Stack: **FastAPI + LangChain + LangGraph + FAISS + OpenAI**. One required endpoint,
`POST /chat`. An explicit, hand-built four-node `StateGraph` — no prebuilt agent helper.

---

## Setup from zero

Prerequisites: **Python 3.11+** (verified on 3.11–3.14, Windows) and an OpenAI API key
(https://platform.openai.com/api-keys). No Docker required.

PowerShell (Windows):

```powershell
# 1. Clone and enter
git clone https://github.com/GrimReaper2002/oc-tanner-rag-agent.git
cd oc-tanner-rag-agent

# 2. Virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# If activation is blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 3. Dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Configure
Copy-Item .env.example .env
# Open .env and set OPENAI_API_KEY=sk-...

# 5. Build the index (one-time). Run from the project root so `scripts` and `app`
#    resolve as packages.
python -m scripts.ingest --source data/acme_corp_customer_policies.txt

# 6. Serve
uvicorn app.main:app --port 8000
```

Configurable in `.env` (all have working defaults — only `OPENAI_API_KEY` is required):
`CHAT_MODEL`, `EMBEDDING_MODEL`, `VECTORSTORE_DIR`, `RETRIEVAL_K` (4),
`RELEVANCE_THRESHOLD` (0.32), `LOG_LEVEL`.

bash (macOS/Linux) equivalents for steps 2–4:

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip && pip install -r requirements.txt
cp .env.example .env   # then edit OPENAI_API_KEY
```

Expected output from the ingest step:

```
Ingestion complete.
  source      : data\acme_corp_customer_policies.txt
  characters  : 5,889
  sections    : 7
  chunks      : 13
  output      : vectorstore
```

Verify health (note `curl.exe` — bare `curl` in PowerShell is an alias for
`Invoke-WebRequest`):

```powershell
curl.exe http://localhost:8000/health
# {"status":"ok","index_loaded":true,"chunk_count":13}
```

First question — PowerShell:

```powershell
curl.exe -s -X POST http://localhost:8000/chat `
  -H "Content-Type: application/json" `
  -d '{\"session_id\":\"demo\",\"message\":\"What is the refund window?\"}'
```

bash (macOS/Linux):

```bash
curl -s -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"demo","message":"What is the refund window?"}'
```

Or use the Swagger UI at `http://localhost:8000/docs` — easiest on any platform, and it
sidesteps shell quoting.

Real request/response pairs for all four scenarios (factual, synthesis, refusal,
multi-turn) plus edge cases are in [`samples/sample_io.md`](samples/sample_io.md).

Run the tests (no API key or network needed), and optionally the answer-quality smoke
eval (needs the index and a key):

```powershell
pytest
python -m scripts.eval
```

---

## API contract

`POST /chat`

```json
// request
{"session_id": "abc-123", "message": "What is the refund window?"}
// response
{"session_id": "abc-123", "response": "...", "sources": [{"section": "1. REFUNDS AND RETURNS", "score": 0.54}]}
```

`session_id` and `response` are always present and named exactly as specified.
`sources` is additive: the section headings behind the answer, for traceability.

`GET /health` → `{"status", "index_loaded", "chunk_count"}`.

Error modes: `422` invalid body, `503` index not built (points at the ingest script),
`502` upstream model/embedding failure (real error logged server-side, never returned).

---

## Architecture

```
START -> contextualize -> retrieve -> (route) -> generate -> END
                                             \-> refuse   -> END
```

- **contextualize** — rewrites a follow-up ("what about clothing?") into a standalone
  query using recent history. Skips the LLM entirely on the first turn.
- **retrieve** — vector search with a relevance floor; below it, returns nothing.
- **route** — a plain Python function on the conditional edge: empty hits → `refuse`,
  else → `generate`. No LLM call.
- **generate** — answers strictly from retrieved chunks under a groundedness prompt.
- **refuse** — a fixed, non-LLM message naming what the documents *do* cover.

State is three fields — `messages`, `query`, `chunks` — and the per-turn `query`/`chunks`
are reset at the start of each turn so context can't leak between turns. Sessions are
LangGraph's `MemorySaver` checkpointer keyed by `thread_id=session_id`; that is the only
session plumbing in the codebase.

Layering (enforced by imports): `rag/` knows nothing about the agent, `agent/` knows
nothing about FastAPI, `api/` knows nothing about LangGraph beyond invoking a compiled
graph.

### Project structure

```
app/
  main.py            FastAPI app + lifespan; loads index and compiles graph once
  config.py          pydantic-settings; all env vars typed with defaults
  schemas.py         ChatRequest / ChatResponse / Source / ErrorResponse
  dependencies.py    provider functions the routes depend on (graph, chunk count)
  llm.py             get_chat_model() / get_embeddings() — the only OpenAI imports
  api/routes.py      POST /chat, GET /health
  rag/
    chunking.py      section-aware splitting with metadata
    store.py         FAISS build_index() / load_index()
    retriever.py     retrieve(query) -> [RetrievedChunk] with a relevance floor
  agent/
    state.py         AgentState TypedDict (3 fields)
    prompts.py       all prompt text, nothing else
    nodes.py         the four node functions + route()
    graph.py         build_graph() -> compiled StateGraph
scripts/
  ingest.py          CLI: build the index from a document
  eval.py            tiny question/expected-fact smoke eval
tests/               chunking, routing, graph, api — run with no key
data/                the sample policy document
samples/             real request/response pairs (the four scenarios + edge probes)
```

---

## Trade-offs made and why

**FAISS over pgvector/Chroma.** The corpus is one small document and the deliverable is
"clone and run in five minutes." FAISS is a local file index — no service, no Docker
daemon, no build toolchain, and the reviewer can delete `vectorstore/` and rebuild it
with one command. For multi-instance production I'd move to pgvector or a managed store
so all workers share one index instead of each holding its own; that swap is contained
to `rag/store.py`.

**`gpt-4o-mini` at temperature 0.** The task is extraction-style grounded answering, not
open generation. The small model is cheap and fast, and temperature 0 makes answers
near-deterministic, which also makes the eval and manual checks stable. Provider choice
is isolated in `app/llm.py`, so swapping to a larger model or another provider is a
two-function change.

**Explicit `StateGraph` over a prebuilt agent.** Required by the assignment, but also the
right call: for a single-source RAG flow the control flow is fixed (contextualize →
retrieve → answer-or-refuse). A tool-calling agent would add an LLM decision — and a
failure mode — where a hardcoded edge is correct, cheaper, and unit-testable.

**Deterministic threshold routing instead of an LLM grader.** Whether retrieval
succeeded is decided by a cosine-similarity threshold and a plain `route()` function,
not a second LLM call. That removes one API call, one source of latency, and one failure
mode, and it's a pure function the tests cover directly. The index uses inner product
over OpenAI's L2-normalized embeddings, so the score *is* raw cosine similarity — more
interpretable in the `sources` output than FAISS's rescaled "relevance" number. The cost
is that the threshold is a knob that needs tuning per corpus: `0.32` was chosen by
inspecting real scores — it sits in the narrow band that keeps genuine answers (the
"US/Canada only" chunk for a Germany question scores 0.35) while refusing off-topic ones
(student discounts tops out at 0.31). That band is deliberately tight here because the
corpus is one small document; a larger corpus would separate more cleanly. I'd re-tune
on held-out questions if the corpus changed.

**Dual groundedness mechanism.** The threshold catches *off-topic* questions (nothing
clears the floor → refuse). The generate prompt catches *on-topic questions the document
doesn't actually answer* — e.g. "how much is the Extended Protection Plan?" retrieves the
right section, but that section says pricing "varies and is shown at checkout" and gives
no number. The threshold can't catch that; only the prompt contract can. Either mechanism
alone leaves a gap, so both are in place.

**Ingest script over an ingest endpoint.** Ingestion is a one-time bootstrap run by the
operator, so it's a CLI. That keeps auth, upload size limits, multipart handling, and
async re-indexing entirely out of the HTTP surface — an endpoint would need all of them.
Re-running without `--rebuild` refuses rather than silently double-writing.

**`MemorySaver` in-process sessions.** Idiomatic in LangGraph and keeps session state out
of the API layer. The explicit limitation: history lives in process memory, so it's lost
on restart and not shared across workers. The production answer is a Redis or Postgres
checkpointer — same interface, different constructor.

**Section-aware chunking.** Splitting on the numbered headings first (then within each
section) means a chunk never straddles two policies, and every chunk carries its section
heading. That buys citable answers (`sources` in the response) and better recall on
category-specific rules like the electronics-vs-clothing restocking distinction.

### What I deliberately left out

- **Reranking / hybrid (BM25) search** — one short document doesn't need it; add when
  recall visibly suffers on a larger corpus.
- **Streaming responses** — nice UX, irrelevant to correctness; add behind the same
  endpoint when there's a real frontend.
- **Auth / rate limiting** — no exposed write surface here; required the moment this is
  internet-facing or the ingest becomes an endpoint.
- **A scored eval set** — shipped a six-case smoke eval (`scripts/eval.py`) as a
  deliberate stopping point; a scored regression set with held-out questions is the next
  step, and I'd build it before touching chunking, `k`, or the threshold.

---

## Known limitations

- Sessions are in-process (`MemorySaver`): lost on restart, not shared across workers.
- Single document / single corpus; the ingest script takes one `--source` at a time.
- The relevance threshold is tuned for this document and would need revisiting for
  another corpus.
- FAISS index is loaded with `allow_dangerous_deserialization=True`; safe here because
  the app only ever loads an index it wrote to a local directory, never an untrusted file.
