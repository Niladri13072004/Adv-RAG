<div align="center">

# 🔎 Advanced RAG Knowledge Assistant

### A multi-model, evidence-first AI assistant for exploring PDFs and Word documents

Upload your files, ask natural-language questions, and get answers from a hybrid retrieval pipeline with adaptive search, answer-quality checks, evaluation metrics, and model-level cost tracking.

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img alt="Gradio" src="https://img.shields.io/badge/Gradio-Chat%20UI-F97316?style=for-the-badge" />
  <img alt="RAG" src="https://img.shields.io/badge/AI-Retrieval--Augmented%20Generation-7C3AED?style=for-the-badge" />
  <img alt="OpenRouter" src="https://img.shields.io/badge/LLM%20Routing-OpenRouter-111827?style=for-the-badge" />
  <img alt="License" src="https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge" />
</p>

**Document Q&A · Hybrid Search · Adaptive Retrieval · Self-Evaluation · Benchmarking · Cost Auditing**

</div>

---

## 📚 Contents

- [Overview](#-overview)
- [Highlights](#-highlights)
- [Architecture](#-architecture)
- [How a question is answered](#-how-a-question-is-answered)
- [Model routing](#-model-routing)
- [Technology stack](#-technology-stack)
- [Project structure](#-project-structure)
- [Setup](#-setup)
- [Launch the app](#-launch-the-app)
- [Use the assistant](#-use-the-assistant)
- [Evaluation and benchmarking](#-evaluation-and-benchmarking)
- [LLM cost tracking](#-llm-cost-tracking)
- [Feature flags](#-feature-flags)
- [Important implementation notes](#-important-implementation-notes)
- [Troubleshooting](#-troubleshooting)
- [Security and privacy](#-security-and-privacy)
- [Roadmap](#-roadmap)
- [License](#-license)

---

## 💡 Overview

**Advanced RAG Knowledge Assistant** is an experimental Retrieval-Augmented Generation (RAG) application built with Python and Gradio. It accepts PDF and DOCX uploads, extracts and chunks their text, builds vector and keyword indexes, and uses those indexes to answer document-specific questions.

The pipeline goes beyond a basic *embed → retrieve → generate* flow. It includes a dedicated question classifier, optional query rewriting and decomposition, multi-query retrieval, Reciprocal Rank Fusion (RRF), configurable reranking, evidence-rescue logic, parent/neighbor expansion, long-context compression, and a multi-stage answer-quality pipeline.

A separate general-question route prevents ordinary knowledge questions from being forced through document retrieval. For document questions, the generation prompt is designed to stay grounded in retrieved evidence and to return **`Not found in document.`** when the retrieved context does not contain the answer.

> **Project goal:** experiment with the trade-offs between retrieval quality, answer reliability, latency, and model cost in a single, inspectable application.

## ✨ Highlights

<table>
  <tr>
    <td width="50%"><h3>🔀 Task-based model routing</h3><p>Use different OpenRouter models for answer generation, query expansion, self-evaluation, reflection, verification, correction, and judging. A designated fallback model is configured for task failures.</p></td>
    <td width="50%"><h3>🧭 Typesafe Jev</h3><p>Classifies question source, type, intent, rewrite need, and decomposition probability through the OpenRouter Decisions API. A Mistral 5 Nano classifier is available as a fallback.</p></td>
  </tr>
  <tr>
    <td><h3>🔎 Hybrid retrieval</h3><p>Combines dense vector search with BM25 lexical retrieval, then merges ranked results using Reciprocal Rank Fusion.</p></td>
    <td><h3>🎯 Configurable reranking</h3><p>Choose MongoDB Rerank 3 Lite, Amazon Rerank V1 or a local MiniLM cross-encoder. The local model can take over if a hosted request fails.</p></td>
  </tr>
  <tr>
    <td><h3>🧩 Adaptive retrieval</h3><p>Changes retrieval and reranking depth by query type, generates complementary search queries, and can rescue missing evidence for broad questions.</p></td>
    <td><h3>📚 Broader document context</h3><p>Neighbor-chunk and parent-document expansion help with holistic, spanning, or analytical questions that depend on several passages.</p></td>
  </tr>
  <tr>
    <td><h3>✅ Answer-quality pipeline</h3><p>Combines self-evaluation, conditional reflection, bounded self-correction, and answer verification for top-level answers.</p></td>
    <td><h3>📊 Evaluation and cost audit</h3><p>Calculates retrieval and LLM-judge metrics and exports per-call token/cost records plus a model-level cost summary.</p></td>
  </tr>
  <tr>
    <td><h3>🗃️ Reusable vector indexes</h3><p>Choose Qwen3 Embedding 8B or Gemini Embedding 2. Chroma keeps separate indexes for each embedding configuration and document set.</p></td>
    <td><h3>📈 Evaluation dashboard</h3><p>Compare context precision and recall before and after reranking, review latency percentiles and inspect individual run traces.</p></td>
  </tr>
</table>

## 🏗️ Architecture

```mermaid
flowchart TD
    A[Upload PDF / DOCX] --> B[Load document text]
    B --> C[Split into chunks + metadata]
    C --> D[Parent-document map]
    C --> E[Embedding model - Qwen3 Embedding 8B or Gemini Embedding 2]
    E --> F[Chroma vector index]
    F --> AB[Build or reuse by model and corpus fingerprint]
    C --> G[BM25 keyword index]

    H[User question] --> I[Normalize + injection cleanup + acronym expansion]
    I --> J[Typesafe Jev classification]
    J -.->|If unavailable| AC[Mistral 5 Nano fallback classification]
    AC -->|GENERAL| K
    AC -->|DOCUMENT| L
    J -->|GENERAL| K[General-answer route + conversation memory]
    J -->|DOCUMENT| L{Decomposition needed?}
    L -->|Yes| M[Generate up to 3 subquestions]
    M --> N[Run retrieval for each subquestion]
    N --> O[Synthesize subanswers]
    L -->|No| P[Optional query rewrite + multi-query expansion]
    P --> Q[Vector search + BM25 search]
    Q --> R[Reciprocal Rank Fusion]
    R --> S[MongoDB, Amazon or local cross-encoder reranking]
    S -->|Hosted reranker fails| AD[Local MiniLM fallback]
    S --> T[Evidence-rescue pass when applicable]
    AD --> T
    T --> U[Optional neighbor + parent expansion]
    U --> V{Compression enabled and context over 6000 characters?}
    V -->|Yes| W[Compress context + preserve query evidence]
    V -->|No| X[Use retrieved context]
    W --> Y[Grounded answer generation]
    X --> Y
    O --> Z[Answer-quality checks]
    Y --> Z
    Z -.-> AJ[Self-evaluation, conditional reflection and correction, verification]
    Z --> AA[Answer + source labels in Gradio]

    R -.->|Hybrid + RRF| AE[Benchmark context precision and recall]
    S -.->|Reranked| AE
    Y -.->|Final context| AE
    K -.-> AF[Benchmark answer judge]
    Z -.-> AF
    AE --> AG[Evaluation dashboard]
    AF --> AG
    H -.-> AH[Run traces and stage latency]
    AH --> AG
    AH -.-> AI[Per-call and per-model cost reports]
```

### Retrieval building blocks

| Component | Role |
|---|---|
| **Vector search** | Finds semantically similar chunks through the configured embedding backend and Chroma. |
| **BM25** | Adds lexical matching for exact terms, phrases, identifiers, and technical vocabulary. |
| **Reciprocal Rank Fusion (RRF)** | Merges the vector and BM25 ranked lists into a combined candidate ranking. |
| **Configurable reranker** | Re-scores question–chunk pairs and promotes the most relevant candidates. |
| **Multi-query retrieval** | Generates up to three complementary search queries when enabled and a sufficiently large chunk set exists. |
| **Evidence rescue** | Searches for additional evidence for document questions classified as spanning, holistic, or reasoning. |
| **Parent and neighbor expansion** | Restores broader surrounding context for holistic, spanning, and analysis requests. |
| **Context compression** | Compresses long retrieved context and then tries to preserve evidence relevant to the original query. |

## 🔄 How a question is answered

1. **Preprocess the question.** The code strips prompt-injection patterns, normalizes the query, and expands configured acronyms.
2. **Classify the request.** The Decider predicts `GENERAL` versus `DOCUMENT`, one query type, one intent, whether rewriting is useful, and—when requested—the probability that decomposition is needed.
3. **Select a route.** General questions use the conversational answer path. Document questions require a built knowledge base.
4. **Decompose when appropriate.** If enabled and the classifier's decomposition probability meets the configured threshold, the question can be split into at most three subquestions. Their answers and retrieval rankings are combined for final synthesis.
5. **Rewrite and expand the search.** The query may be rewritten; multi-query mode may create up to three search variants.
6. **Retrieve and rank.** Each query runs vector and BM25 retrieval. RRF fuses the results, and the selected model can rerank the combined candidates.
7. **Recover and expand evidence.** For selected broad query types, the pipeline can retrieve additional evidence and expand to neighboring chunks or parent documents.
8. **Prepare answer context.** If compression is enabled and the context exceeds 6,000 characters, compression runs and a preservation step attempts to retain query-relevant evidence.
9. **Generate and check the answer.** The answer-generation prompt requests a direct, context-grounded answer. Self-evaluation runs first; reflection is conditional on detected uncertainty or quality concerns; self-correction is triggered when needed; verification checks support against the context.
10. **Return the response.** The Gradio chat displays the answer and, for document answers, source filenames and page labels when available.

### Query classification vocabulary

| Field | Values or behavior |
|---|---|
| `question_source` | `GENERAL` or `DOCUMENT` |
| `query_type` | `factual`, `definition`, `concept`, `numerical`, `spanning`, `holistic`, `reasoning` |
| `intent` | `fact_lookup`, `explanation`, `comparison`, `calculation`, `summarization`, `procedure`, `recommendation`, `analysis`, `other` |
| `should_rewrite` | Whether rewriting is likely to improve retrieval |
| `decomposition_probability` | Probability returned by the Decider; threshold defaults to `0.80` |

### Adaptive retrieval depth

| Query type | Dense candidates per search | BM25 candidates | Reranker limit |
|---|---:|---:|---:|
| Definition or numerical | 10 | 5 | 3 |
| Factual | 12 | 6 | 3 |
| Concept or reasoning | 15 | 7 | 5 |
| Spanning | 18 | 9 | 6 |
| Holistic | 20 | 10 | 8 |

## 🧠 Model routing

The question classifier uses `DECIDER_MODEL`. The chat tasks below use `TASK_MODELS`, with a shared fallback configured through `TASK_FALLBACKS`.

| Task | Configured model | Purpose |
|---|---|---|
| Question classification | `typesafe/jev-1.16` | Dedicated Decider API call for question source, query type, intent, rewrite decision, and decomposition probability |
| General routing / fallback classification | `mistralai/mistral-5-nano` | Backup classification and optional ambiguity detection |
| Query rewriting | `z-ai/glm-5.3-flash` | Rewrites a query when the classifier indicates that rewriting should help |
| Conversation summary | `mistralai/mistral-5-flash` | Summarizes older conversation turns |
| Multi-query generation | `deepseek/deepseek-v4.1-flash-1214` | Generates complementary search queries |
| Subquestion generation | `mistralai/mistral-5-nano` | Produces a maximum of three focused subquestions |
| Answer generation | `deepseek/deepseek-v4.1-flash-1214` | Generates answers for document and general-question paths |
| Context compression | `mistralai/mistral-5-flash` | Compresses long retrieved context |
| Self-evaluation | `anthropic/claude-haiku-5.5` | Checks grounded support, completeness, and confidence |
| Self-reflection | `anthropic/claude-haiku-5.5` | Critiques answers when the initial evaluation suggests a problem |
| Answer verification | `minimax/minimax-m3.1-flash` | Checks whether the answer is supported by the retrieved context |
| Self-correction | `anthropic/claude-haiku-5.5` | Revises an answer when evaluation or verification triggers correction |
| LLM judge | `deepseek/deepseek-v4.1-flash-1214` | Scores benchmark answers and supplies the separate context judge |
| Fallback for configured tasks | `nvidia/nemotron-3.5-super-vl:free` | Designated OpenRouter fallback when a task's primary call fails |

The model configuration is centralized in `TASK_MODELS`, with `TASK_FALLBACKS` defining the fallback chain. Change model IDs there to experiment with quality, latency, reliability, or cost. The Decider uses its separate Decisions API route rather than the normal chat-completions path.

The context judge uses the primary judge model only. Query rewriting uses GLM through OpenRouter without a fixed upstream provider. The cost trace shows which provider handled each request.

### Embedding and reranking models

Set these options independently of the chat models. Restart the app after changing them and upload the files again.

| Setting | Model | Backend | Role |
|---|---|---|---|
| `ACTIVE_EMBEDDING=qwen` **(default)** | Qwen3 Embedding 8B · `qwen/qwen3-embedding-8b` | OpenRouter | 4,096 dimensions with a retrieval instruction on queries only |
| `ACTIVE_EMBEDDING=gemini` | Gemini Embedding 2 · `gemini-embedding-2` | Google via LangChain | 768 dimensions |
| `ACTIVE_RERANKER=mongodb` **(default)** | MongoDB Rerank 3 Lite · `mongodb/rerank-3-lite` | OpenRouter | Score and reorder candidate chunks |
| `ACTIVE_RERANKER=amazon` | Amazon Rerank V1 · `amazon/rerank-v1` | OpenRouter | Alternative hosted reranker |
| `ACTIVE_RERANKER=local` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Sentence Transformers | Local reranking or fallback |

The app checks vector counts and dimensions. It also checks reranking indices and scores before reordering the original documents, preserving source metadata. If a hosted reranker fails or returns invalid results, the local cross-encoder takes over when enabled. The first local run may need to download weights.

### Index reuse

Chroma stores each index under `chroma_db/<model_hash>/<corpus_hash>/`. The first hash covers the embedding provider, model, dimensions, query instruction, chunking and rewrite settings. The second covers the ordered chunk text and metadata. A matching `index_manifest.json` and complete chunk ID set allow reuse.

Changing only the reranker can reuse the same vectors. Switching embeddings selects a separate index and leaves earlier collections intact. A missing manifest is normal on the first upload. Look for `[INDEX] Built` or `[INDEX] Reusing` in the console.

## 🧰 Technology stack

| Layer | Technology visible in the current source |
|---|---|
| User interface | Gradio Blocks, Chatbot, File upload, status box, evaluation button |
| Document loading | LangChain `PyPDFLoader`, `Docx2txtLoader` |
| Chunking | LangChain `MarkdownTextSplitter`; configured chunk size `1000`, overlap `200` |
| Vector store | Chroma via `langchain-chroma` |
| Keyword retrieval | `rank-bm25` / `BM25Okapi` |
| Reranking | OpenRouter rerank API or Sentence Transformers `CrossEncoder` with `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM calls | OpenAI-compatible client configured for OpenRouter |
| Classification | Typesafe Jev endpoint through OpenRouter |
| Embeddings | Qwen3 Embedding 8B via OpenRouter or Gemini Embedding 2 via Google and LangChain |
| Observability | JSONL traces, context metrics, latency percentiles and a Gradio evaluation dashboard |
| Utilities | `python-dotenv`, `requests`, JSON/CSV reporting, Python logging via console output |

> **Index compatibility.** Use the same embedding configuration for ingestion and search. Changing the reranker alone leaves the vector space unchanged.

## 🗂️ Project structure

```text
project-root/
├── main.py                       # Gradio UI, RAG pipeline, model routing and evaluation
├── rag_observability.py          # Traces, latency summaries and context metrics
├── dashboard.py                  # Embedded and standalone evaluation dashboard
├── README.md                     # Project documentation
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment-variable template, if included in the repository
├── .gitignore                    # Files excluded from version control
├── LICENSE                       # MIT license, if included
├── src/
│   └── config.py                 # Loads API configuration used by main.py
├── test.json                     # Evaluation dataset (create this for benchmarking)
├── chroma_db/                    # Persistent indexes by model and corpus
│   └── <model_hash>/<corpus_hash>/index_manifest.json
├── rag_traces.jsonl              # Per-run trace records
├── evaluation_results.json       # Generated benchmark report
├── openrouter_per_llm_cost_trace.csv   # Per-call token and cost trace
└── openrouter_per_llm_cost_summary.csv # Aggregated usage/cost by actual model
```

Generated files and local data directories may not exist until you run the relevant workflows. Open **Evaluation dashboard** in Gradio to inspect the latest results.

## ⚙️ Setup

### 1. Requirements

- Python **3.10 or newer**
- An OpenRouter API key for the configured LLM tasks and the Decider endpoint
- A Google Gemini API key **if you choose the Gemini embedding implementation**
- The project dependencies listed in `requirements.txt`

### 2. Clone the repository

Replace the placeholder URL with your repository URL:

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

Already have the project locally? Open a terminal in the project root.

### 3. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows, use `py -3.11 -m venv .venv` if the default Python interpreter cannot install the pinned dependencies.

### 5. Configure environment variables

Create a `.env` file in the project root (copy `.env.example` if the repository includes one) and set the keys used by the selected configuration:

```dotenv
OPENROUTER_API_KEY=replace_with_your_key
GEMINI_API_KEY=
ACTIVE_EMBEDDING=qwen
ACTIVE_RERANKER=mongodb
ENABLE_LOCAL_RERANK_FALLBACK=true
EMBEDDING_BATCH_SIZE=32
RETRIEVAL_API_TIMEOUT=30
CHROMA_INDEX_ROOT=chroma_db
GEMINI_EMBEDDING_USD_PER_M=0.20
ENABLE_RAG_TRACING=true
RAG_TRACE_FILE=rag_traces.jsonl
ENABLE_CONTEXT_EVALUATION=true
CONTEXT_EVAL_MAX_CHARS=180000
DASHBOARD_SHOW_QUESTION_TEXT=false
```

`src/config.py` imports `OPENROUTER_API_KEY` and `GEMINI_API_KEY`. Ensure that `src/config.py` loads `.env` before reading those values, or export the variables in your shell before starting Python. Never commit real API keys or include them in screenshots, benchmark files, or issue reports.

### 6. Check the application modules

```bash
python -m py_compile main.py rag_observability.py dashboard.py
```

Use matching versions of the three modules. The benchmark imports `matched_context_summary` from `rag_observability.py`.

## ▶️ Launch the app

After installing dependencies and configuring the API keys, run the following command from the project root.

```bash
python main.py
```

Open the local URL printed by Gradio. The app starts with `demo.launch()`.

## 💬 Use the assistant

1. Launch the Gradio interface.
2. Upload one or more **PDF** or **DOCX** files.
3. Wait for the **Knowledge Base Ready** status.
4. Ask a direct question about the uploaded content, or ask a broader question that requires several sections to be synthesized.
5. Review the answer and the source filename/page labels shown in the chat.
6. Use **Clear Chat** to reset the in-memory conversation history and summary.
7. To benchmark the system, prepare `test.json`, upload the documents referenced by that dataset, and click **Run Evaluation**.

### Example questions

- “Summarize the main argument of this document.”
- “Which technologies are mentioned, and what are they used for?”
- “List the important dates, figures, and percentages.”
- “Compare the two approaches described in these files.”
- “What evidence supports this conclusion?”
- “Is the requested information present in the uploaded documents?”

For document questions, the assistant is instructed to avoid unsupported additions and use `Not found in document.` when the retrieved context does not contain the requested information. Retrieval can still miss evidence; use evaluation and error analysis rather than assuming every answer is correct.

## 📊 Evaluation and benchmarking

`main.py` includes a benchmark runner that loads **`test.json` from the current working directory**. The Gradio **Run Evaluation** button invokes this evaluation path. Upload the source documents before starting. The runner checks for a loaded retriever when the dataset contains questions labeled `DOCUMENT`. It clears the classification and search-query caches at the start of each benchmark.

### Test dataset format

The dataset must be a **JSON array**, not CSV. Each item requires `question`, `reference_answer`, and `category`. The `keywords` and `relevant_sources` fields are optional, but they enable additional retrieval metrics.

```json
[
  {
    "question": "What is the purpose of the cooling system?",
    "reference_answer": "The cooling system removes excess heat from the process.",
    "category": "concept",
    "id": "D01",
    "expected_source": "DOCUMENT",
    "reference_claims": ["The cooling system removes excess heat from the process."],
    "keywords": ["cooling system", "excess heat", "process"],
    "relevant_sources": [
      {"filename": "engineering-manual.pdf", "page": 3},
      {"filename": "engineering-manual.pdf", "page": 7}
    ]
  },
  {
    "question": "What is the reported operating temperature?",
    "reference_answer": "The reported operating temperature is 85 °C.",
    "category": "factual",
    "keywords": ["85 °C", "operating temperature"],
    "relevant_sources": [
      {"filename": "engineering-manual.pdf", "page": 12}
    ]
  }
]
```

**Annotation rules:**

- `question`: the exact test question sent to the system.
- `reference_answer`: the answer used by the LLM judge as the benchmark reference.
- `category`: a grouping label used for category-level statistics. Labels such as `factual`, `definition`, `concept`, `numerical`, `spanning`, `holistic`, and `reasoning` are useful.
- `id` identifies a question across runs.
- `expected_source` records the expected `DOCUMENT` or `GENERAL` route.
- `reference_claims` optionally lists individual facts for context recall. Otherwise the judge extracts them from the reference answer.
- `keywords`: optional terms used for keyword-based coverage and ranking proxies. They are matched as case-insensitive substrings in retrieved text.
- `relevant_sources`: optional ground-truth source annotations. Each `filename` should match the uploaded file's basename. `page` uses **one-based page numbers**; set `page` to `null` (or omit the page value) to mark the entire file as relevant.

Example for a document-level annotation where the entire file is relevant:

```json
{
  "relevant_sources": [
    {"filename": "engineering-manual.pdf", "page": null}
  ]
}
```

### Metrics produced

| Metric | What it measures | Annotation required |
|---|---|---|
| LLM-judge pass rate (`accuracy` in the results JSON) | Percentage with a mean judge score of at least 7/10 across accuracy, completeness and relevance. Pipeline failures count as misses. Judge errors are excluded | `reference_answer` |
| Judge accuracy | Mean answer-accuracy score from 0–10 | `reference_answer` |
| Judge completeness | Mean answer-completeness score from 0–10 | `reference_answer` |
| Judge relevance | Mean answer-relevance score from 0–10 | `reference_answer` |
| Keyword coverage | Fraction of annotated keywords found anywhere in retrieved source text | `keywords` |
| Keyword Recall@3 | Fraction of annotated keywords found in the top three ranked results | `keywords` and ranked results |
| Keyword MRR@3 | Reciprocal rank of the first top-three result that contains any annotated keyword | `keywords` and ranked results |
| Precision@3 | Relevant source results among the top three, divided by three | `relevant_sources` |
| Recall@3 | Annotated relevant sources recovered in the top three relative to the annotated source set | `relevant_sources` |
| MRR@3 | Reciprocal rank of the first relevant source in the top three | `relevant_sources` |
| NDCG@3 | Ranking quality of the top three using binary source relevance | `relevant_sources` |
| Average response time | End-to-end time measured for each evaluated question | None |
| P50, P90, P95 and P99 latency | Median and tail answer times, also grouped by predicted route, query type and execution path | None |
| Context precision | Rank-aware relevance of evidence at each checkpoint | Reference answer or claims |
| Context recall | Fraction of reference claims supported by evidence | Reference answer or claims |
| Routing | Expected versus predicted route and document questions routed to general answers | `expected_source` |
| Traced runs and trace errors | Benchmark traces recorded and runs marked as errors | Tracing enabled |
| Pipeline failures and judge errors | Distinguishes answer generation failures from scoring errors | None |
| Category statistics | Per-category pass rate, time, and judge scores | `category` |
| Failed-question report | Questions below the judge pass threshold, with expected and generated answers | `reference_answer` |

**Metric interpretation:** keyword metrics are useful proxies, but they do not replace source-level relevance labels. Standard Precision/Recall/MRR/NDCG require `relevant_sources`; questions without the applicable annotations are excluded from those metric averages. The default ranking cutoff is **K = 3**.

The source ranking is captured after evidence rescue and before parent expansion. Multiple chunks from one labeled page count once. With a single relevant page ranked first, Precision@3 is **33.33%** because the denominator stays at three. Recall@3 and MRR@3 can both be perfect.

### Context precision and recall

The context judge evaluates three checkpoints, `hybrid_rrf` after fusion, `reranked` before evidence rescue and `final_context` after context preparation.

- **Context precision** averages precision at each rank marked relevant. It rewards placing useful evidence early.
- **Context recall** measures the fraction of reference claims supported by the evidence at that checkpoint.
- **Matched comparisons** use `matched_context_metrics` to compare fusion and reranking on the same questions. Check the evaluated counts before comparing averages. General routes and unavailable judgments have no checkpoint score.
- **Unanswerable questions** need a separate check that the assistant correctly abstained. A high context score alone cannot establish that a fact is absent from a document.

Set `ENABLE_CONTEXT_EVALUATION=false` to skip the extra semantic judging calls. This setting is independent of answer verification.

Answer latency excludes the separate benchmark judging calls. Inspect `latency_by_source`, `latency_by_query_type` and `latency_by_execution` for breakdowns.

### Evaluation output

A completed evaluation writes:

```text
evaluation_results.json
```

The report contains aggregate scores, keyword and source-level retrieval metrics when annotations are available, category statistics, failed questions, detailed per-question results, and average response time.

The evaluation runner also exports the LLM usage audit files described in the next section. Results are based on the model outputs and labels in that run; an LLM judge is a useful evaluation signal, not a substitute for manual validation or a gold-standard human review.

### Evaluation dashboard

Expand **Evaluation dashboard** in Gradio and click **Refresh evaluation** after the run. Alternatively, run `python dashboard.py` locally. Use `benchmark_id` to filter `rag_traces.jsonl`, then match each result’s `trace_id` to its stage timings, skipped steps, errors and fallback events.

### Example benchmark results

One seven-question run used a five-chunk CV, Qwen3 Embedding 8B and MongoDB Rerank 3 Lite. Four questions targeted the CV, including one unanswerable question. Three tested general knowledge or reasoning.

| Measure | Observed result |
|---|---:|
| Judge pass rate | 7/7 |
| Expected routes matched | 7/7 |
| Pipeline failures / answer judge errors | 0 / 0 |
| Keyword coverage and Recall@3 | 100% each on 3 labeled questions |
| Source Precision@3 / Recall@3 | 33.33% / 100% on 4 labeled questions |
| Source MRR@3 / NDCG@3 | 1.00 / 1.00 |
| Mean answer latency / P50 | 9.83 s / 10.91 s |
| Mean document / general latency | 15.44 s / 2.35 s |
| Traced runs / trace errors | 7 / 0 |
| Recorded cost across 48 calls | $0.00469827 |

| Context checkpoint | Scored questions | Precision | Recall |
|---|---:|---:|---:|
| Hybrid + RRF | 3 | 94.44% | 100% |
| Reranked | 4 | 100% | 100% |
| Final context | 4 | 100% | 100% |

One hybrid checkpoint judgment failed. On the **three matched questions**, precision rose from 94.44% to 100% after reranking and recall stayed at 100%. This small run checks the pipeline on one CV. It cannot predict performance on larger collections or isolate how much time routing saves.

## 💸 LLM cost tracking

The OpenRouter call wrapper records token usage and reported request cost when available. The ledger also includes Decisions API calls, document and query embeddings, reranking and benchmark judging. The reports are regenerated as calls are recorded, helping preserve partial benchmark traces if a run is interrupted.

### Generated reports

| File | Contents |
|---|---|
| `openrouter_per_llm_cost_trace.csv` | One row per recorded call, including timestamp, task, primary/fallback attempt, configured and actual model, provider, input/output/total tokens, reported cost, cost availability, request ID, search units, estimates, latency and trace identifiers where available |
| `openrouter_per_llm_cost_summary.csv` | Aggregated call counts, token totals, known cumulative cost, and counts of calls with or without reported cost, grouped by actual model |

The console log also reports task, model, token usage, cost when returned by the API, and pipeline-stage timings such as routing, rewriting, retrieval, generation, self-evaluation, reflection, correction, and verification.

> **Cost caveat.** Reported API costs and estimates are tracked separately. Local reranking records zero API cost. Gemini estimates use about four characters per token and the configured rate in `GEMINI_EMBEDDING_USD_PER_M`. A benchmark resets the ledger and retains indexing entries from the latest upload. Archive the reports before the next run.

## 🎛️ Feature flags

The following values are configured near the top of `main.py` in the supplied source:

| Flag | Current value | Effect / notes |
|---|---:|---|
| `DECIDER_ENABLED` | `True` | Enables the dedicated Decider-based question classifier; the Mistral classifier is the fallback route. |
| `DECIDER_DECOMPOSITION_THRESHOLD` | `0.80` | Probability threshold used to decide whether decomposition is needed. |
| `ENABLE_REWRITING` | `False` | Rewrites every uploaded chunk before indexing when enabled; this can add upload latency and LLM cost. |
| `ENABLE_QUERY_REWRITE` | `True` | Allows query rewriting when the classifier indicates it is useful. |
| `ENABLE_GENERAL_ROUTING` | `True` | Routes general questions to the general-answer path. |
| `ENABLE_SUBQUESTION_DECOMPOSITION` | `True` | Allows complex questions to be split into subquestions. |
| `ENABLE_MULTI_QUERY` | `True` | Enables multi-query retrieval when its runtime conditions are met. |
| `ENABLE_RERANKING` | `True` | Applies the selected reranker to retrieved candidates. |
| `ENABLE_PARENT_RETRIEVAL` | `True` | Enables neighbor and parent-document expansion for selected query types/intents. |
| `ENABLE_CONTEXT_COMPRESSION` | `True` | Compresses contexts longer than 6,000 characters when enabled. |
| `ENABLE_HUMAN_CLARIFICATION` | `False` | Enables ambiguity detection and a clarification question before answering. Evaluation turns this off. |
| `ENABLE_SELF_EVALUATION` | `True` | Checks grounded support, completeness, confidence, and feedback. |
| `ENABLE_SELF_REFLECTION` | `True` | Runs conditionally if the initial evaluation indicates uncertainty or a quality issue. |
| `ENABLE_SELF_CORRECTION` | `True` | Revises an answer when evaluation or reflection indicates a problem; verification may also trigger correction. |
| `ENABLE_ANSWER_VERIFICATION` | `True` | Runs the final support check against retrieved evidence. |

Tune one or a small number of flags at a time and rerun the same labelled dataset. Record the change, model configuration, and benchmark outputs so that comparisons remain interpretable.

## 🧩 Important implementation notes

- **Conversation memory is in-process.** General answers use recent history and a conversation summary. When the history grows to ten or more turns, the code summarizes older turns and retains a small recent window. Restarting the process clears this in-memory chat state.
- **Question and search-query caches are bounded.** The classifier uses an LRU cache with a maximum of 256 entries, and generated search queries use a cache with a maximum of 512 entries. The document-upload path clears these caches.
- **Index reuse is model-aware.** Uploading a new set changes the active retrieval state. Stored collections for other configurations remain on disk.
- **Tracing and context evaluation are independent.** Set `ENABLE_RAG_TRACING` and `ENABLE_CONTEXT_EVALUATION` separately. Context judging adds model calls to a benchmark.
- **Chat requests** use a 30-second SDK timeout and zero SDK retries. Self-evaluation and verification request up to 1,024 completion tokens each.

## 🛠️ Troubleshooting

### The verifier returns empty content

Check the finish reason and reasoning token count. A response can exhaust the completion limit before producing visible JSON. Check the cost trace for a fallback attempt.

### `OPENROUTER_API_KEY` is missing

Set `OPENROUTER_API_KEY` in the shell or in `.env`, and verify that `src/config.py` reads the environment before exporting the variable to `main.py`. The same key is used for normal OpenRouter calls and the Decider endpoint.

### Gemini embedding authentication fails

Set `GEMINI_API_KEY` when using `ACTIVE_EMBEDDING=gemini`. Restart the app and upload your files again.

### Chroma or embedding dimensions do not match

Check the active model, vector dimensions and manifest. A missing manifest is normal on first upload. Look for `[INDEX] Built` or `[INDEX] Reusing` in the terminal.

### The assistant says “Please upload documents first.”

Upload at least one supported `.pdf` or `.docx` file and wait for **Knowledge Base Ready**. For evaluation, load the same source documents used in the `relevant_sources` annotations before running `test.json`.

### Retrieval metrics show `N/A`

- Add `keywords` to calculate keyword metrics.
- Add `relevant_sources` to calculate Precision@3, Recall@3, MRR@3, and NDCG@3.
- Ensure annotated filenames match uploaded basenames and page numbers use one-based indexing.
- Check that the benchmark is evaluating document questions against an initialized knowledge base.

### Cost is reported as unavailable

The cost trace relies on usage metadata returned by the provider. A call can be recorded even when the API does not include a cost field; inspect `Cost Available` and `Calls With Missing Cost` instead of assuming a missing cost is zero.

### The evaluation message refers to `dashboard.py`

Ensure `dashboard.py` is alongside `main.py` and exports `render_dashboard`. Refresh the dashboard after evaluation and verify that `evaluation_results.json` exists in the working directory.

## 🔐 Security and privacy

- The embedded dashboard hides question text by default. Review standalone reports, traces, console logs and local indexes for sensitive data before sharing.
- Keep `.env` out of version control and never paste API keys into code, screenshots, logs shared publicly, or benchmark datasets.
- Uploaded content is processed by the application, but the configured embedding provider and LLM APIs may receive document text, retrieved passages, questions, and prompts. **Do not describe this setup as fully local or private by default.** Review the data-handling terms of the providers you enable before uploading sensitive documents.
- `main.py` contains prompt-injection cleanup and grounded-generation instructions, but these are defense-in-depth measures, not a guarantee against prompt injection or incorrect answers.
- Use synthetic or redacted documents for public demos and benchmark examples when the underlying data is confidential.

## 🗺️ Roadmap

- [ ] Add automated smoke tests for document ingestion, each retrieval stage, answer checks, and evaluation outputs.
- [ ] Isolate active indexes and conversation memory by user session.
- [ ] Add clickable citations with document and page references.
- [ ] Add benchmark configuration for retrieval depth, reranking, compression, and model ablations.
- [ ] Add streaming responses and clearer stage-by-stage progress in the Gradio UI.
- [ ] Add deployment documentation and a verified Docker configuration.

## 📄 License

This project declares the **MIT License**. See [`LICENSE`](LICENSE) in the repository if the file is included.

---

<div align="center">

### ⭐ Building a better RAG system, one measured iteration at a time.

If this project is useful for learning, experimentation, or benchmarking, consider starring the repository and sharing reproducible results.

</div>
