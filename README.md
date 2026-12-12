---
title: Advanced RAG Knowledge Assistant
emoji: 🔎
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.38.0
app_file: main.py
pinned: false
license: mit
---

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

The pipeline goes beyond a basic *embed → retrieve → generate* flow. It includes a dedicated question classifier, optional query rewriting and decomposition, multi-query retrieval, Reciprocal Rank Fusion (RRF), cross-encoder reranking, evidence-rescue logic, parent/neighbor expansion, long-context compression, and a multi-stage answer-quality pipeline.

A separate general-question route prevents ordinary knowledge questions from being forced through document retrieval. For document questions, the generation prompt is designed to stay grounded in retrieved evidence and to return **`Not found in document.`** when the retrieved context does not contain the answer.

> **Project goal:** experiment with the trade-offs between retrieval quality, answer reliability, latency, and model cost in a single, inspectable application.

## ✨ Highlights

<table>
  <tr>
    <td width="50%"><h3>🔀 Task-based model routing</h3><p>Use different OpenRouter models for answer generation, query expansion, self-evaluation, reflection, verification, correction, and judging. A designated fallback model is configured for task failures.</p></td>
    <td width="50%"><h3>🧭 Perplexity Decider</h3><p>Classifies question source, type, intent, rewrite need, and decomposition probability through the OpenRouter Decisions API. A Qwen-based classifier is available as a fallback.</p></td>
  </tr>
  <tr>
    <td><h3>🔎 Hybrid retrieval</h3><p>Combines dense vector search with BM25 lexical retrieval, then merges ranked results using Reciprocal Rank Fusion.</p></td>
    <td><h3>🎯 Cross-encoder reranking</h3><p>Reranks candidate chunks with <code>cross-encoder/ms-marco-MiniLM-L-6-v2</code> before selecting answer context.</p></td>
  </tr>
  <tr>
    <td><h3>🧩 Adaptive retrieval</h3><p>Changes retrieval and reranking depth by query type, generates complementary search queries, and can rescue missing evidence for broad questions.</p></td>
    <td><h3>📚 Broader document context</h3><p>Neighbor-chunk and parent-document expansion help with holistic, spanning, or analytical questions that depend on several passages.</p></td>
  </tr>
  <tr>
    <td><h3>✅ Answer-quality pipeline</h3><p>Combines self-evaluation, conditional reflection, bounded self-correction, and answer verification for top-level answers.</p></td>
    <td><h3>📊 Evaluation and cost audit</h3><p>Calculates retrieval and LLM-judge metrics and exports per-call token/cost records plus a model-level cost summary.</p></td>
  </tr>
</table>

## 🏗️ Architecture

```mermaid
flowchart TD
    A[Upload PDF / DOCX] --> B[Load document text]
    B --> C[Split into chunks + metadata]
    C --> D[Parent-document map]
    C --> E[Embedding model]
    E --> F[Chroma vector index]
    C --> G[BM25 keyword index]

    H[User question] --> I[Normalize + injection cleanup + acronym expansion]
    I --> J[Perplexity Decider classification]
    J -->|GENERAL| K[General-answer route + conversation memory]
    J -->|DOCUMENT| L{Decomposition needed?}
    L -->|Yes| M[Generate up to 3 subquestions]
    M --> N[Run retrieval for each subquestion]
    N --> O[Synthesize subanswers]
    L -->|No| P[Optional query rewrite + multi-query expansion]
    P --> Q[Vector search + BM25 search]
    Q --> R[Reciprocal Rank Fusion]
    R --> S[Cross-encoder reranking]
    S --> T[Evidence-rescue pass when applicable]
    T --> U[Optional neighbor + parent expansion]
    U --> V{Context over 6000 characters?}
    V -->|Yes| W[Compress context + preserve query evidence]
    V -->|No| X[Use retrieved context]
    W --> Y[Grounded answer generation]
    X --> Y
    O --> Z[Answer-quality checks]
    Y --> Z
    Z --> AA[Answer + source labels in Gradio]
```

### Retrieval building blocks

| Component | Role |
|---|---|
| **Vector search** | Finds semantically similar chunks through the configured embedding backend and Chroma. |
| **BM25** | Adds lexical matching for exact terms, phrases, identifiers, and technical vocabulary. |
| **Reciprocal Rank Fusion (RRF)** | Merges the vector and BM25 ranked lists into a combined candidate ranking. |
| **Cross-encoder reranker** | Re-scores question–chunk pairs and promotes the most relevant candidates. |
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
6. **Retrieve and rank.** Each query runs vector and BM25 retrieval. RRF fuses the results, and the cross-encoder can rerank the combined candidates.
7. **Recover and expand evidence.** For selected broad query types, the pipeline can retrieve additional evidence and expand to neighboring chunks or parent documents.
8. **Prepare answer context.** If the context exceeds 6,000 characters, compression runs and a preservation step attempts to retain query-relevant evidence.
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

## 🧠 Model routing

The source configures model selection by task rather than using one model for every operation. These are the model IDs in the supplied `TASK_MODELS` mapping; access and availability depend on the relevant API account and model provider.

| Task | Configured model | Purpose |
|---|---|---|
| Question classification | `perplexity/pplx-decider-flash-v1.2` | Dedicated Decider API call for question source, query type, intent, rewrite decision, and decomposition probability |
| General routing / fallback classification | `qwen/qwen3.7-flash` | Standard task route and Qwen-based classification fallback |
| Query rewriting | `qwen/qwen3.7-flash` | Rewrites a query when the classifier indicates that rewriting should help |
| Conversation summary | `qwen/qwen3.7-flash` | Summarizes older conversation turns |
| Multi-query generation | `deepseek/deepseek-v4.1-flash` | Generates complementary search queries |
| Subquestion generation | `qwen/qwen3.7-flash` | Produces a maximum of three focused subquestions |
| Answer generation | `openai/gpt-6-luna` | Generates answers for document and general-question paths |
| Context compression | `qwen/qwen3.7-flash` | Compresses long retrieved context |
| Self-evaluation | `anthropic/claude-haiku-5.5` | Checks grounded support, completeness, and confidence |
| Self-reflection | `anthropic/claude-haiku-5.5` | Critiques answers when the initial evaluation suggests a problem |
| Answer verification | `xiaomi/mimo-v2.6-flash` | Checks whether the answer is supported by the retrieved context |
| Self-correction | `deepseek/deepseek-v4.1-flash-1017` | Revises an answer when evaluation or verification triggers correction |
| LLM judge | `deepseek/deepseek-v4.1-flash` | Scores benchmark answers for accuracy, completeness, and relevance |
| Fallback for configured tasks | `nvidia/nemotron-3.5-super-vl:free` | Designated OpenRouter fallback when a task's primary call fails |

The model configuration is centralized in `TASK_MODELS`, with `TASK_FALLBACKS` defining the fallback chain. Change model IDs there to experiment with quality, latency, reliability, or cost. The Decider uses its separate Decisions API route rather than the normal chat-completions path.

## 🧰 Technology stack

| Layer | Technology visible in the current source |
|---|---|
| User interface | Gradio Blocks, Chatbot, File upload, status box, evaluation button |
| Document loading | LangChain `PyPDFLoader`, `Docx2txtLoader` |
| Chunking | LangChain `MarkdownTextSplitter`; configured chunk size `1000`, overlap `200` |
| Vector store | Chroma via `langchain-chroma` |
| Keyword retrieval | `rank-bm25` / `BM25Okapi` |
| Reranking | Sentence Transformers `CrossEncoder` with `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM calls | OpenAI-compatible client configured for OpenRouter |
| Classification | Perplexity Decider endpoint through OpenRouter |
| Alternate embedding options still in the conflicted source | Hugging Face `BAAI/bge-small-en-v1.5` **or** Google `gemini-embedding-2` with 768 output dimensions |
| Utilities | `python-dotenv`, `requests`, JSON/CSV reporting, Python logging via console output |

> **Embedding setup needs a deliberate choice.** The uploaded `main.py` contains both a Hugging Face embedding branch and a Gemini embedding branch inside unresolved merge conflicts. Keep one implementation, ensure its imports and API configuration are consistent, and use the same backend when creating and querying the Chroma index.

## 🗂️ Project structure

```text
project-root/
├── main.py                       # Gradio UI, RAG pipeline, model routing and evaluation
├── README.md                     # Project documentation
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment-variable template, if included in the repository
├── .gitignore                    # Files excluded from version control
├── LICENSE                       # MIT license, if included
├── src/
│   └── config.py                 # Loads API configuration used by main.py
├── test.json                     # Evaluation dataset (create this for benchmarking)
├── chroma_db/                    # Local Chroma data directory in the newer code branch
├── evaluation_results.json       # Generated benchmark report
├── openrouter_per_llm_cost_trace.csv   # Per-call token and cost trace
└── openrouter_per_llm_cost_summary.csv # Aggregated usage/cost by actual model
```

Generated files and local data directories may not exist until you run the relevant workflows. The standalone `dashboard.py` mentioned by a status message in `main.py` is **not present in the supplied project snapshot**; the JSON and CSV reports can be inspected directly.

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

If `requirements.txt` is missing or stale, reconcile it with the imports in `main.py` after resolving the merge conflicts. The exact dependency set depends on which embedding implementation you keep.

### 5. Configure environment variables

Create a `.env` file in the project root (copy `.env.example` if the repository includes one) and set the keys used by the selected configuration:

```dotenv
OPENROUTER_API_KEY=your_openrouter_api_key
GEMINI_API_KEY=your_gemini_api_key  # needed only if using Gemini embeddings
```

`src/config.py` imports `OPENROUTER_API_KEY` and `GEMINI_API_KEY`. Ensure that `src/config.py` loads `.env` before reading those values, or export the variables in your shell before starting Python. Never commit real API keys or include them in screenshots, benchmark files, or issue reports.

### 6. Resolve source conflicts before launch

Before running the app, search `main.py` for all three merge markers:

```text

Resolve each conflicted section and run a syntax check:

```bash
python -m py_compile main.py
```

Continue only when this command completes without a `SyntaxError`. The current uploaded source does not pass this check because the merge markers remain in the file.

## ▶️ Launch the app

Once the source conflicts are resolved and dependencies are installed:

```bash
python main.py
```

Open the local URL printed by Gradio. The app is configured to use port `7860` by default in one of the `demo.launch()` variants, while hosting environments may provide a `PORT` environment variable. If you are deploying to a hosted environment, verify the final launch configuration after resolving the conflict.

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

`main.py` includes a benchmark runner that loads **`test.json` from the current working directory**. The Gradio **Run Evaluation** button invokes this evaluation path. Load the source documents into the app before running the benchmark; otherwise document questions may be answered with the “Please upload documents first.” response and the resulting retrieval measurements will not be meaningful.

### Test dataset format

The dataset must be a **JSON array**, not CSV. Each item requires `question`, `reference_answer`, and `category`. The `keywords` and `relevant_sources` fields are optional, but they enable additional retrieval metrics.

```json
[
  {
    "question": "What is the purpose of the cooling system?",
    "reference_answer": "The cooling system removes excess heat from the process.",
    "category": "concept",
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
- `keywords`: optional terms used for keyword-based coverage and ranking proxies. They are matched as case-insensitive substrings in retrieved text.
- `relevant_sources`: optional ground-truth source annotations. Each `filename` should match the uploaded file's basename. `page` uses **one-based page numbers**; set `page` to `null` (or omit the page value) to mark the entire file as relevant.

Example for a document-level annotation where the entire file is relevant:

```json
"relevant_sources": [
  {"filename": "engineering-manual.pdf", "page": null}
]
```

### Metrics produced

| Metric | What it measures | Annotation required |
|---|---|---|
| LLM-judge pass rate (`accuracy` in the results JSON) | Percentage of questions whose mean judge score—accuracy, completeness, and relevance—is at least 7/10 | `reference_answer` |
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
| Category statistics | Per-category pass rate, time, and judge scores | `category` |
| Failed-question report | Questions below the judge pass threshold, with expected and generated answers | `reference_answer` |

**Metric interpretation:** keyword metrics are useful proxies, but they do not replace source-level relevance labels. Standard Precision/Recall/MRR/NDCG require `relevant_sources`; questions without the applicable annotations are excluded from those metric averages. The default ranking cutoff is **K = 3**.

### Evaluation output

A completed evaluation writes:

```text
evaluation_results.json
```

The report contains aggregate scores, keyword and source-level retrieval metrics when annotations are available, category statistics, failed questions, detailed per-question results, and average response time.

The evaluation runner also exports the LLM usage audit files described in the next section. Results are based on the model outputs and labels in that run; an LLM judge is a useful evaluation signal, not a substitute for manual validation or a gold-standard human review.

## 💸 LLM cost tracking

The OpenRouter call wrapper records token usage and reported request cost when available. The Decider's successful Decisions API requests are also added to the audit ledger. The reports are regenerated as calls are recorded, helping preserve partial benchmark traces if a run is interrupted.

### Generated reports

| File | Contents |
|---|---|
| `openrouter_per_llm_cost_trace.csv` | One row per recorded successful call, including timestamp, task, primary/fallback attempt, configured and actual model, provider, input/output/total tokens, reported cost, cost availability, and request ID |
| `openrouter_per_llm_cost_summary.csv` | Aggregated call counts, token totals, known cumulative cost, and counts of calls with or without reported cost, grouped by actual model |

The console log also reports task, model, token usage, cost when returned by the API, and pipeline-stage timings such as routing, rewriting, retrieval, generation, self-evaluation, reflection, correction, and verification.

> **Cost caveat:** the totals represent costs reported by the API for the calls captured in the current in-memory audit ledger. If a provider response omits cost metadata, that call is counted as missing cost rather than silently assigned a guessed price. A benchmark run clears the ledger at its start, so the generated CSVs reflect that run's calls rather than a permanent lifetime billing history.

## 🎛️ Feature flags

The following values are configured near the top of `main.py` in the supplied source:

| Flag | Current value | Effect / notes |
|---|---:|---|
| `DECIDER_ENABLED` | `True` | Enables the dedicated Decider-based question classifier; the Qwen classifier is the fallback route. |
| `DECIDER_DECOMPOSITION_THRESHOLD` | `0.80` | Probability threshold used to decide whether decomposition is needed. |
| `ENABLE_REWRITING` | `False` | Rewrites every uploaded chunk before indexing when enabled; this can add upload latency and LLM cost. |
| `ENABLE_QUERY_REWRITE` | `True` | Allows query rewriting when the classifier indicates it is useful. |
| `ENABLE_GENERAL_ROUTING` | `True` | Routes general questions to the general-answer path. |
| `ENABLE_SUBQUESTION_DECOMPOSITION` | `True` | Allows complex questions to be split into subquestions. |
| `ENABLE_MULTI_QUERY` | `True` | Enables multi-query retrieval when its runtime conditions are met. |
| `ENABLE_RERANKING` | `True` | Applies cross-encoder reranking to retrieved candidates. |
| `ENABLE_PARENT_RETRIEVAL` | `True` | Enables neighbor and parent-document expansion for selected query types/intents. |
| `ENABLE_CONTEXT_COMPRESSION` | `True` | Declared in the source; the current answer path checks context length before compressing, but this flag is not wired into that branch in the supplied snapshot. |
| `ENABLE_HUMAN_CLARIFICATION` | `False` | Enables ambiguity detection and a clarification question before answering. Evaluation turns this off. |
| `ENABLE_SELF_EVALUATION` | `True` | Checks grounded support, completeness, confidence, and feedback. |
| `ENABLE_SELF_REFLECTION` | `True` | Runs conditionally if the initial evaluation indicates uncertainty or a quality issue. |
| `ENABLE_SELF_CORRECTION` | `True` | Revises an answer when evaluation or reflection indicates a problem; verification may also trigger correction. |
| `ENABLE_ANSWER_VERIFICATION` | `True` | Runs the final support check against retrieved evidence. |

Tune one or a small number of flags at a time and rerun the same labelled dataset. Record the change, model configuration, and benchmark outputs so that comparisons remain interpretable.

## 🧩 Important implementation notes

- **Conversation memory is in-process.** General answers use recent history and a conversation summary. When the history grows to ten or more turns, the code summarizes older turns and retains a small recent window. Restarting the process clears this in-memory chat state.
- **Question and search-query caches are bounded.** The classifier uses an LRU cache with a maximum of 256 entries, and generated search queries use a cache with a maximum of 512 entries. The document-upload path clears these caches.
- **The current upload path rebuilds the active indexes.** Processing a new upload resets active retrieval state and attempts to remove an existing `chroma_db` directory before building the new index. Do not treat this as a multi-user, durable document store without changing the lifecycle and persistence logic.
- **Embedding implementation is unresolved in the supplied file.** Use exactly one embedding backend and align the installed package, initialization code, API key, and Chroma index configuration.
- **The context-compression flag is not currently a reliable switch.** In the supplied code, compression is triggered by the 6,000-character threshold; the `ENABLE_CONTEXT_COMPRESSION` variable is declared but not consulted in that branch.
- **The README is not a source-code repair.** Remove merge markers and test imports, client initialization, document ingestion, one question, a small benchmark, and cost export before treating the application as deployable.

## 🛠️ Troubleshooting

### `SyntaxError` pointing at `>>>>>>>` or another merge marker

This is caused by unresolved Git merge-conflict text in `main.py`. Resolve every conflict and run `python -m py_compile main.py` before attempting to launch Gradio.

### `OPENROUTER_API_KEY` is missing

Set `OPENROUTER_API_KEY` in the shell or in `.env`, and verify that `src/config.py` reads the environment before exporting the variable to `main.py`. The same key is used for normal OpenRouter calls and the Decider endpoint.

### Gemini embedding authentication fails

This applies only if you keep the `GoogleGenerativeAIEmbeddings` implementation. Set `GEMINI_API_KEY` (or the supported Google API key variable in the embedding initialization) and verify that the Gemini embedding model is available to your account. If you choose the Hugging Face embedding alternative, remove the Gemini implementation and its conflicting lines instead.

### Chroma or embedding dimensions do not match

Choose one embedding backend consistently. If you change embedding models or dimensions, rebuild the collection rather than querying vectors created by a different embedding model. The current upload path removes and rebuilds the local `chroma_db` directory when it reaches that initialization step.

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

The supplied project snapshot does not include that file. Open `evaluation_results.json` and the two cost CSVs directly, or implement a dashboard that consumes those outputs.

## 🔐 Security and privacy

- Keep `.env` out of version control and never paste API keys into code, screenshots, logs shared publicly, or benchmark datasets.
- Uploaded content is processed by the application, but the configured embedding provider and LLM APIs may receive document text, retrieved passages, questions, and prompts. **Do not describe this setup as fully local or private by default.** Review the data-handling terms of the providers you enable before uploading sensitive documents.
- `main.py` contains prompt-injection cleanup and grounded-generation instructions, but these are defense-in-depth measures, not a guarantee against prompt injection or incorrect answers.
- Use synthetic or redacted documents for public demos and benchmark examples when the underlying data is confidential.

## 🗺️ Roadmap

- [ ] Resolve and remove all merge-conflict markers; consolidate client and embedding initialization.
- [ ] Add automated smoke tests for document ingestion, each retrieval stage, answer checks, and evaluation outputs.
- [ ] Wire `ENABLE_CONTEXT_COMPRESSION` into the actual compression branch.
- [ ] Add persistent, user-isolated knowledge-base management rather than replacing the active local store on every upload.
- [ ] Add clickable citations with document and page references.
- [ ] Build a dashboard for `evaluation_results.json` and per-model cost reports.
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
