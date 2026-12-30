import copy
import json
import os
import re
import hashlib
import uuid
import time
import traceback
import csv
import math
from datetime import datetime, timezone
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
import gradio as gr
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import MarkdownTextSplitter
from openai import OpenAI
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from src.config import GEMINI_API_KEY, OPENROUTER_API_KEY
import requests
import time

# ============================================================
# PERPLEXITY DECIDER CONFIGURATION
# ============================================================

DECIDER_ENABLED = True

DECIDER_MODEL = "typesafe/jev-1.16"

DECIDER_API_URL = (
    "https://openrouter.ai/api/alpha/decisions"
)

DECIDER_TIMEOUT = 30

# Initial threshold for decomposition.
# Tune this against your labelled benchmark dataset.
DECIDER_DECOMPOSITION_THRESHOLD = 0.80

# These fields define the expected output schema.
VALID_QUESTION_SOURCES = {
    "GENERAL",
    "DOCUMENT",
}

VALID_QUERY_TYPES = {
    "factual",
    "definition",
    "concept",
    "numerical",
    "spanning",
    "holistic",
    "reasoning",
}

VALID_INTENTS = {
    "fact_lookup",
    "explanation",
    "comparison",
    "calculation",
    "summarization",
    "procedure",
    "recommendation",
    "analysis",
    "other",
}

parent_docs = {}
chat_history = []
pending_clarification = None
conversation_summary = ""
knowledge_bases = {}
vectordb = None
retriever = None
bm25 = None
all_chunks = None
#========================================
# FEATURE FLAGS
# ============================================================

ENABLE_REWRITING = False          # Set True only if you want every chunk LLM-rewritten on upload
ENABLE_QUERY_REWRITE = True
ENABLE_GENERAL_ROUTING = True
ENABLE_SUBQUESTION_DECOMPOSITION = True

ENABLE_MULTI_QUERY = True
ENABLE_RERANKING = True
ENABLE_PARENT_RETRIEVAL = True
ENABLE_CONTEXT_COMPRESSION = True
ENABLE_HUMAN_CLARIFICATION = False

ENABLE_SELF_EVALUATION = True
ENABLE_SELF_REFLECTION = True
ENABLE_SELF_CORRECTION = True
ENABLE_ANSWER_VERIFICATION = True

client = None

def get_openrouter_client():
    global client
    if client is None:
        if not OPENROUTER_API_KEY:
            raise RuntimeError("OPENROUTER_API_KEY is not configured")
        client = OpenAI(
            api_key=OPENROUTER_API_KEY,
            base_url="https://openrouter.ai/api/v1",
            timeout=30.0, max_retries=0,
        )
    return client

# Runtime result, not a feature-enable flag.
# Your subquestion-detection logic should determine this value.
is_subquestion = False

# ============================================================
# MODEL CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class ModelConfig:
    provider: Literal["gemini","openrouter"]
    model: str
    temperature: float = 0.0

# ============================================================
# FINALIZED TASK-TO-MODEL ROUTING
#
# Step 1  : General routing
# Step 2  : Query rewriting
# Step 3  : Conversation summary
# Step 4  : Multi-query generation
# Step 5  : Subquestion detection
# Step 6  : Answer generation
# Step 7  : Context compression
# Step 8  : Self-evaluation
# Step 9  : Self-reflection
# Step 10 : Answer verification
# Step 11 : Self-correction
# Step 12 : LLM judge
# ============================================================

TASK_MODELS = {

    # Step 1
    "routing": ModelConfig(
        "openrouter",
        "mistralai/mistral-5-nano",
    ),

    # Step 2
    "query_rewrite": ModelConfig(
        "openrouter",
        "z-ai/glm-5.3-flash",
    ),

    # Step 3
    "conversation_summary": ModelConfig(
        "openrouter",
        "mistralai/mistral-5-flash",
    ),

    # Step 4
    "multi_query": ModelConfig(
        "openrouter",
        "deepseek/deepseek-v4.1-flash-1214",
    ),

    # Step 5
    "subquestion_detection": ModelConfig(
        "openrouter",
        "mistralai/mistral-5-nano",
    ),

    # Step 6
    "answer_generation": ModelConfig(
        "openrouter",
        "deepseek/deepseek-v4.1-flash-1214",
    ),

    # Step 7
    "context_compression": ModelConfig(
        "openrouter",
        "mistralai/mistral-5-flash",
    ),

    # Step 8
    "self_evaluation": ModelConfig(
        "openrouter",
        "anthropic/claude-haiku-5.5",
    ),

    # Step 9
    "self_reflection": ModelConfig(
        "openrouter",
        "anthropic/claude-haiku-5.5",
    ),

    # Step 10
    "verification": ModelConfig(
        "openrouter",
        "minimax/minimax-m3.1-flash",
    ),

    # Step 11
    "self_correction": ModelConfig(
        "openrouter",
        "anthropic/claude-haiku-5.5",
    ),

    # Step 12
    "llm_judge": ModelConfig(
        "openrouter",
        "deepseek/deepseek-v4.1-flash-1214",
    ),
}
# ============================================================
# FALLBACK CONFIGURATION
# ============================================================

FALLBACK_MODEL = ModelConfig(
    provider="openrouter",
    model="nvidia/nemotron-3.5-super-vl:free",
    temperature=0.0,
)

TASK_FALLBACKS = {
    task: [FALLBACK_MODEL]
    for task in TASK_MODELS
}

load_dotenv()
from rag_observability import (
    TRACE_ENABLED, TRACE_FILE, STAGES, trace_session, trace_span, traced,
    trace_update, trace_event, trace_usage, trace_id, question_hash,
    context_units, trace_chunk_ids, merge_context_units, evaluate_context, context_summary, matched_context_summary,
    latency_summary, read_traces,
)
ENABLE_CONTEXT_EVALUATION = os.getenv("ENABLE_CONTEXT_EVALUATION", "true").lower() == "true"
client = OpenAI(
    api_key=OPENROUTER_API_KEY or os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    timeout=30.0, max_retries=0,
)



# ============================================================
# RETRIEVAL CONFIGURATION (separate from chat TASK_MODELS)
# ============================================================

# Change these defaults or set the corresponding environment variables.
# Re-upload the documents after changing the embedding configuration.
ACTIVE_EMBEDDING = os.getenv("ACTIVE_EMBEDDING", "qwen").strip().lower()
ACTIVE_RERANKER = os.getenv("ACTIVE_RERANKER", "mongodb").strip().lower()

EMBEDDING_MODELS = {
    "gemini": ModelConfig("gemini", "gemini-embedding-2"),
    "qwen": ModelConfig("openrouter", "qwen/qwen3-embedding-8b"),
}
EMBEDDING_DIMENSIONS = {"gemini": 768, "qwen": 4096}
RERANKING_MODELS = {
    "mongodb": ModelConfig("openrouter", "mongodb/rerank-3-lite"),
    "amazon": ModelConfig("openrouter", "amazon/rerank-v1"),
}
LOCAL_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
ENABLE_LOCAL_RERANK_FALLBACK = (
    os.getenv("ENABLE_LOCAL_RERANK_FALLBACK", "true").lower() == "true"
)
RETRIEVAL_API_TIMEOUT = float(os.getenv("RETRIEVAL_API_TIMEOUT", "30"))
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
CHROMA_INDEX_ROOT = os.getenv("CHROMA_INDEX_ROOT", "chroma_db")
QWEN_QUERY_INSTRUCTION = (
    "Given a question, retrieve relevant document passages that answer it."
)
# Optional estimate ONLY. Set to 0 for a confirmed free-tier account or
# override with your applicable Gemini text-input rate in USD per million.
GEMINI_EMBEDDING_USD_PER_M = float(
    os.getenv("GEMINI_EMBEDDING_USD_PER_M", "0.20")
)

if ACTIVE_EMBEDDING not in EMBEDDING_MODELS:
    raise ValueError("ACTIVE_EMBEDDING must be gemini or qwen.")
if ACTIVE_RERANKER not in {*RERANKING_MODELS, "local"}:
    raise ValueError("ACTIVE_RERANKER must be mongodb, amazon or local.")
if EMBEDDING_BATCH_SIZE < 1 or RETRIEVAL_API_TIMEOUT <= 0:
    raise ValueError("Retrieval batch size and timeout must be positive.")
if not math.isfinite(GEMINI_EMBEDDING_USD_PER_M) or GEMINI_EMBEDDING_USD_PER_M < 0:
    raise ValueError("Gemini embedding rate must be finite and non-negative.")


# ============================================================
# OPENROUTER REAL-TIME COST TRACKING
# ============================================================

cost_audit_log = []
last_index_cost_entries = []
active_index_identity = None

def record_decision_cost(
    task,
    model,
    result,
    latency=None,
    ):
    """
    Record a successful Decisions API request in the existing
    cost audit so it appears in both CSV files.
    """

    usage = result.get("usage", {})

    if not isinstance(usage, dict):
        usage = {}

    # Support both Decisions API and Chat Completions field names.
    prompt_tokens = usage.get("prompt_tokens")
    if prompt_tokens is None:
        prompt_tokens = usage.get("input_tokens")

    completion_tokens = usage.get("completion_tokens")
    if completion_tokens is None:
        completion_tokens = usage.get("output_tokens")

    total_tokens = usage.get("total_tokens")

    # Derive the total if the API did not report it.
    if (
        total_tokens is None
        and prompt_tokens is not None
        and completion_tokens is not None
    ):
        total_tokens = prompt_tokens + completion_tokens

    # Prefer the actual cost reported by OpenRouter.
    raw_cost = usage.get("cost")

    if raw_cost is None:
        raw_cost = result.get("cost")

    try:
        actual_cost = (
            float(raw_cost)
            if raw_cost is not None
            else None
        )
    except (TypeError, ValueError):
        actual_cost = None

    entry = {
        "Timestamp UTC": datetime.now(timezone.utc).isoformat(),
        "Task": task,
        "Attempt": "primary",
        "Configured Model": model,
        "Actual Model": result.get("model") or model,
        "Provider": result.get("provider") or "openrouter",
        "Prompt Tokens": prompt_tokens,
        "Completion Tokens": completion_tokens,
        "Total Tokens": total_tokens,
        "Cost (USD)": actual_cost,
        "Cost Available": actual_cost is not None,
        "Request ID": result.get("id"),
        "Latency (sec)": latency,
    }

    trace_usage(entry)
    cost_audit_log.append(entry)

    print(
        f"[COST] Task={task} | "
        f"Model={entry['Actual Model']} | "
        f"Input Tokens={prompt_tokens if prompt_tokens is not None else 'unknown'} | "
        f"Output Tokens={completion_tokens if completion_tokens is not None else 'unknown'} | "
        f"Total Tokens={total_tokens if total_tokens is not None else 'unknown'} | "
        f"Cost={'$' + format(actual_cost, '.8f') if actual_cost is not None else 'unavailable'}"
    )

    # Regenerate both CSV files.
    export_cost_audit()

COST_TRACE_FILE = "openrouter_per_llm_cost_trace.csv"
COST_SUMMARY_FILE = "openrouter_per_llm_cost_summary.csv"


def _to_dict(obj):
    """Convert SDK response objects into dictionaries safely."""
    if isinstance(obj, dict):
        return obj

    if hasattr(obj, "model_dump"):
        return obj.model_dump()

    if hasattr(obj, "to_dict"):
        return obj.to_dict()

    return {}

def record_retrieval_cost(task, model, result, *, provider, attempt="primary",
                          latency=None, estimated_tokens=None, estimated_cost=None):
    """Record retrieval usage, never treat estimates as actual billed cost."""
    usage = _to_dict(result.get("usage"))
    prompt_tokens = usage.get("prompt_tokens", usage.get("input_tokens"))
    total_tokens = usage.get("total_tokens", prompt_tokens)
    raw_cost = usage.get("cost")
    if raw_cost is None:
        raw_cost = result.get("cost")
    try:
        actual_cost = float(raw_cost) if raw_cost is not None else None
        if actual_cost is not None and (not math.isfinite(actual_cost) or actual_cost < 0):
            actual_cost = None
    except (TypeError, ValueError):
        actual_cost = None
    if actual_cost is not None:
        estimated_cost = None
    entry = {
        "Timestamp UTC": datetime.now(timezone.utc).isoformat(),
        "Task": task,
        "Attempt": attempt,
        "Configured Model": model,
        "Actual Model": result.get("model") or model,
        "Provider": result.get("provider") or provider,
        "Prompt Tokens": prompt_tokens,
        "Completion Tokens": None,
        "Total Tokens": total_tokens,
        "Cost (USD)": actual_cost,
        "Cost Available": actual_cost is not None,
        "Request ID": result.get("id"),
        "Search Units": usage.get("search_units"),
        "Estimated Input Tokens": estimated_tokens,
        "Estimated Cost (USD)": estimated_cost,
        "Latency (sec)": latency,
    }
    trace_usage(entry)
    cost_audit_log.append(entry)
    print(f"[RETRIEVAL COST] {task} | {entry['Actual Model']} | "
          f"actual={actual_cost} | estimated={estimated_cost} | latency={latency}")
    try:
        export_cost_audit()
    except OSError as exc:
        # Logging failure must not cause a successful paid request to be repeated.
        print(f"Cost audit export failed: {exc}")

def export_cost_audit():
    """Export per-call usage and aggregate costs by actual model."""

    trace_fields = [
        "Timestamp UTC",
        "Task",
        "Attempt",
        "Configured Model",
        "Actual Model",
        "Provider",
        "Prompt Tokens",
        "Completion Tokens",
        "Total Tokens",
        "Cost (USD)",
        "Cost Available",
        "Request ID",
        "Search Units",
        "Estimated Input Tokens",
        "Estimated Cost (USD)",
        "Latency (sec)",
        "Trace ID",
        "Span ID",
    ]

    # Detailed trace: one row per successful API response.
    with open(
        COST_TRACE_FILE, "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=trace_fields)
        writer.writeheader()
        writer.writerows(cost_audit_log)

    # Aggregate trace by the model that actually served each request.
    summary = {}

    for entry in cost_audit_log:
        model = entry["Actual Model"] or entry["Configured Model"]

        if model not in summary:
            summary[model] = {
                "Model": model,
                "Calls": 0,
                "Prompt Tokens": 0,
                "Completion Tokens": 0,
                "Total Tokens": 0,
                "Known Cost (USD)": 0.0,
                "Calls With Known Cost": 0,
                "Calls With Missing Cost": 0,
                "Estimated Cost (USD)": 0.0,
                "Calls With Estimated Cost": 0,
                "Search Units": 0,
            }

        row = summary[model]
        row["Calls"] += 1

        for field in (
            "Prompt Tokens",
            "Completion Tokens",
            "Total Tokens",
        ):
            row[field] += entry[field] or 0

        cost = entry["Cost (USD)"]

        if cost is not None:
            row["Known Cost (USD)"] += cost
            row["Calls With Known Cost"] += 1
        else:
            row["Calls With Missing Cost"] += 1
        estimate = entry.get("Estimated Cost (USD)")
        if estimate is not None:
            row["Estimated Cost (USD)"] += estimate
            row["Calls With Estimated Cost"] += 1
        row["Search Units"] += entry.get("Search Units") or 0

    summary_fields = [
        "Model",
        "Calls",
        "Prompt Tokens",
        "Completion Tokens",
        "Total Tokens",
        "Known Cost (USD)",
        "Calls With Known Cost",
        "Calls With Missing Cost",
        "Estimated Cost (USD)",
        "Calls With Estimated Cost",
        "Search Units",
    ]

    with open(
        COST_SUMMARY_FILE, "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary.values())

    known_costs = [
        entry["Cost (USD)"]
        for entry in cost_audit_log
        if entry["Cost (USD)"] is not None
    ]

    print("\n========== COST AUDIT ==========")
    print(f"Recorded calls (including local reranking): {len(cost_audit_log)}")
    print(f"Calls with known API cost: {len(known_costs)}")
    print(f"Calls missing cost data: {len(cost_audit_log) - len(known_costs)}")
    print(f"Known cumulative cost: ${sum(known_costs):.8f}")
    print(f"Estimated additional cost: ${sum(entry.get('Estimated Cost (USD)') or 0 for entry in cost_audit_log):.8f}")
    print(f"Detailed trace: {COST_TRACE_FILE}")
    print(f"Model summary: {COST_SUMMARY_FILE}")
    print("================================")

@traced("chat_api")
def _call_openrouter(
    model: str,
    prompt: str,
    temperature: float = 0.0,
    task: str = "unknown",
    attempt: str = "primary", ) -> str:

    request_extra_body = {
        "usage": {"include": True}
    }
    
    # Pin DeepSeek V4.1 Flash to the selected provider.
    # if model == "deepseek/deepseek-v4.1-flash":
    #     request_extra_body["provider"] = {
    #         "order": ["open-inference"],
    #         "allow_fallbacks": False,
    #     }

    # if model == "deepseek/deepseek-v4.1-flash-1017":
    #     request_extra_body["provider"] = {
    #         "order": ["deepinfra"],
    #         "allow_fallbacks": False,
    #     }

    api_started = time.perf_counter()
    request_options = {}

    if task in ("self_evaluation", "verification"):
        request_options["max_tokens"] = 1024

    response = get_openrouter_client().chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=temperature,
        extra_body=request_extra_body,
        **request_options,
    )
    print(
        f"[RESPONSE DEBUG] task={task}, "
        f"model={model}, "
        f"provider={getattr(response, 'provider', None)}, "
        f"finish_reason={response.choices[0].finish_reason}, "
        f"usage={response.usage}"
    )
    payload = _to_dict(response)
    usage = _to_dict(payload.get("usage"))

    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    total_tokens = usage.get("total_tokens")

    if total_tokens is None:
        if prompt_tokens is not None and completion_tokens is not None:
            total_tokens = prompt_tokens + completion_tokens

    raw_cost = usage.get("cost")

    try:
        actual_cost = (
            float(raw_cost)
            if raw_cost is not None
            else None
        )
    except (TypeError, ValueError):
        actual_cost = None

    entry = {
        "Timestamp UTC": datetime.now(timezone.utc).isoformat(),
        "Task": task,
        "Attempt": attempt,
        "Configured Model": model,
        "Actual Model": payload.get("model") or model,
        "Provider": payload.get("provider"),
        "Prompt Tokens": prompt_tokens,
        "Completion Tokens": completion_tokens,
        "Total Tokens": total_tokens,
        "Cost (USD)": actual_cost,
        "Cost Available": actual_cost is not None,
        "Request ID": payload.get("id"),
        "Latency (sec)": time.perf_counter() - api_started,
    }

    trace_usage(entry)
    cost_audit_log.append(entry)

    print(
        f"[COST] Task={task} | "
        f"Attempt={attempt} | "
        f"Model={entry['Actual Model']} | "
        f"Tokens={total_tokens if total_tokens is not None else 'unknown'} | "
        f"Cost={'$' + format(actual_cost, '.8f') if actual_cost is not None else 'unavailable'}"
    )

    export_cost_audit()

    content = response.choices[0].message.content

    if not content:
        raise ValueError("OpenRouter returned empty content")

    return content.strip()

@traced("decision_api")
def call_decider(state, questions, task_name="decision"):
    """
    Send a structured decision request to Perplexity Decider
    through OpenRouter.
    """

    api_key = OPENROUTER_API_KEY or os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY environment variable is missing."
        )

    trace_update(model=DECIDER_MODEL, task=task_name)
    payload = {
        "model": DECIDER_MODEL,
        "state": state,
        "questions": questions,
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    start_time = time.perf_counter()

    try:
        response = requests.post(
            DECIDER_API_URL,
            headers=headers,
            json=payload,
            timeout=DECIDER_TIMEOUT,
        )

        response.raise_for_status()
        result = response.json()

    except requests.RequestException as exc:
        raise RuntimeError(
            f"Decider API request failed: {exc}"
        ) from exc

    except ValueError as exc:
        raise RuntimeError(
            "Decider returned an invalid JSON response."
        ) from exc

    latency = time.perf_counter() - start_time

    answers = result.get("answers")

    record_decision_cost(
        task=task_name,
        model=DECIDER_MODEL,
        result=result,
        latency=latency,
    )

    if not isinstance(answers, dict):
        nested = result.get("data", {})

        if isinstance(nested, dict):
            answers = nested.get("answers")

    if not isinstance(answers, dict):
        raise RuntimeError(
            "Decider response did not contain a valid 'answers' object. "
            f"Response keys: {list(result.keys())}"
        )

    usage = result.get("usage", {})

    if not isinstance(usage, dict):
        usage = {}

    reported_cost = usage.get("cost", result.get("cost"))

    print("\n" + "=" * 55)
    print("TASK      :", task_name)
    print("MODEL     :", DECIDER_MODEL)
    print(f"LATENCY   : {latency:.3f} seconds")

    if reported_cost is not None:
        print(f"COST      : ${float(reported_cost):.8f}")
    else:
        print("COST      : Not reported in response")

    print("=" * 55)

    return {
        "answers": answers,
        "usage": usage,
        "latency": latency,
        "cost": reported_cost,
        "raw_response": result,
    }

def call_llm(task, prompt):
    """Execute the configured chat model, then its existing fallback chain."""
    config = TASK_MODELS[task]
    fallback_chain = TASK_FALLBACKS.get(task, [])

    print("\n" + "=" * 50)
    print(f"TASK      : {task}")
    print(f"PROVIDER  : {config.provider}")
    print(f"MODEL     : {config.model}")
    print("=" * 50)

    last_error = None

    # ==========================================
    # 1. Try the Primary Model
    # ==========================================
    try:
        return _call_openrouter(
            config.model,
            prompt,
            config.temperature,
            task = task,
            attempt = "primary",
        )

    except Exception as e:
        last_error = e
        print(f"Primary model failed for task '{task}': {e}")

    # ==========================================
    # 2. Try OpenRouter Free Model as Fallback
    # ==========================================
    for fallback in fallback_chain:

        # Only allow the designated OpenRouter fallback.
        if (
            fallback.provider != "openrouter"
            or fallback.model != "nvidia/nemotron-3.5-super-vl:free"
        ):
            continue

        # Don't retry the same model.
        if fallback.model == config.model:
            continue

        print("\n" + "=" * 50)
        print("USING FALLBACK MODEL")
        print("PROVIDER : OpenRouter")
        print(f"MODEL    : {fallback.model}")
        print("=" * 50)

        try:
            return _call_openrouter(
                fallback.model,
                prompt,
                fallback.temperature,
                task = task,
                attempt = "fallback",
            )

        except Exception as e:
            last_error = e
            print(f"Fallback model failed: {e}")

    # ==========================================
    # 3. Both Primary and Fallback Failed
    # ==========================================
    raise RuntimeError(
        f"LLM task '{task}' failed. "
        f"Last error: {last_error}"
    ) from last_error
            
@traced("answer_generation")
def generate_answer(prompt):
    """
    Generate answer from the selected LLM.
    Also performs light post-processing.
    """

    response = call_llm(
        task="answer_generation",
        prompt=prompt
    )

    if not isinstance(response, str):
        response = str(response)

    response = response.strip()

    # Remove markdown fences
    if response.startswith("```"):
        response = response.replace("```", "").strip()

    # Remove leading "Answer:"
    if response.lower().startswith("answer:"):
        response = response[7:].strip()

    # Remove surrounding quotes
    response = response.strip('"').strip("'")

    return response

@traced("general_generation")
def answer_general_question(question):
    """Answer a general question using recent conversation memory."""
    global chat_history
    global conversation_summary

    # Get the six most recent completed conversation turns.
    recent_turns = chat_history[-6:]

    history_text = "\n\n".join(
        f"User: {q}\nAssistant: {a}"
        for q, a in recent_turns
    )

    summary_text = (
        conversation_summary.strip()
        or "(No conversation summary yet.)"
    )

    history_text = (
        history_text
        or "(No recent conversation history.)"
    )

    # Debug logging
    print(
        "[MEMORY DEBUG] General answer context: "
        f"summary_present={bool(conversation_summary.strip())}, "
        f"history_turns={len(recent_turns)}, "
        f"history_chars={len(history_text)}"
    )

    prompt = f"""You are a knowledgeable, precise, and helpful conversational AI assistant.

    <task>
    Answer the user's current question clearly, accurately, and directly.
    </task>

    <conversation_memory_rules>
    1. Use the conversation summary and recent history as context for follow-up questions.

    2. Treat explicit statements made by the user about themselves, including their name,
       preferences, and background, as user-provided facts that can be recalled later.

    3. If the user asks what they previously said or asks about a personal fact they shared,
       check the summary and recent history before answering.

    4. Do not claim the user never told you something when that information appears in the
       supplied summary or history. Do not invent personal details that are not present.

    5. Prior assistant acknowledgements can help interpret the conversation, but the user's
       own statements are the primary evidence for facts about the user.
    </conversation_memory_rules>

    <guidelines>
    1. Lead directly with the answer without introductory filler or meta-commentary.
    2. Provide accurate, well-structured information proportional to the complexity of the question.
    3. Preserve exact terminology, formulas, units, and standard conventions.
    4. If a question is open-ended or has multiple valid interpretations, address the primary interpretation concisely.
    </guidelines>

    <conversation_context>
      <conversation_summary>
      {summary_text}
      </conversation_summary>

      <recent_history>
      {history_text}
      </recent_history>
    </conversation_context>

    <current_question>
    {question}
    </current_question>

    Answer:"""

    return generate_answer(prompt)

@traced("self_evaluation")
def self_evaluate(question, context, answer):
    print("=" * 60)
    print("SELF EVAL CONTEXT LENGTH:", len(context))
    print("=" * 60)

    prompt = f"""You are an impartial Retrieval-Augmented Generation (RAG) Quality Evaluator.

    <task>
    Evaluate the candidate Answer against the provided Retrieved Context and User Question across two dimensions: Grounded Support and Completeness.
    </task>

    <evaluation_rubric>
    1. supported (boolean):
    - true: Every factual claim, number, unit, date, and entity relationship in the Answer is directly supported by or logically entailed by the Retrieved Context (or the Answer appropriately states "Not found in document." when the context lacks the answer).
    - false: The Answer introduces external facts, fabricates details, or contradicts the Retrieved Context.
    2. complete (boolean):
    - true: The Answer addresses all parts of the User Question that can be answered from the Retrieved Context.
    - false: The Answer omits key relevant facts, numbers, or qualifiers present in the Retrieved Context.
    3. confidence (integer 0-10):
    - 9-10: Fully grounded, complete, exact figures/names preserved.
    - 7-8: Grounded and accurate, with only minor stylistic or non-essential omissions.
   - 4-6: Partially complete or contains ambiguous phrasing that needs refinement.
   - 0-3: Unsupported claims, hallucinated figures, or fails to answer the question despite evidence in the context.
   </evaluation_rubric>

   <question>
   {question}
   </question>

    <retrieved_context>
    {context[:4000]}
    </retrieved_context>

    <candidate_answer>
    {answer}
    </candidate_answer>

    <output_contract>
    Return ONLY a single valid JSON object matching this exact schema (no markdown fences, no prose):
    {{
    "supported": true,
    "complete": true,
    "confidence": 10,
    "feedback": "concise explanation of any missing facts or unsupported claims, or empty string if perfect"
    }}
    </output_contract>"""

    try:
        response = call_llm(
            task="self_evaluation",
            prompt=prompt
        )
        print("\nRAW SELF EVAL")
        print(response)

        result = _extract_json_object(response)
        result.setdefault("evaluation_failed", False)
        return result

    except Exception as e:
        print("\nSELF EVAL ERROR:")
        print(str(e))

        return {
            "supported": False,
            "complete": False,
            "confidence": 0,
            "feedback": "Self-evaluation failed; answer is unverified.",
            "evaluation_failed": True,
        }

@traced("self_reflection")
def self_reflect(question, context, answer, evaluation_feedback=""):
    prompt = f"""You are a Critical Self-Reflection Agent for a RAG system.

    <task>
    Critically inspect the Current Answer against the Question, Retrieved Context, and Initial Evaluation Feedback to detect subtle flaws before final delivery.
    </task>

    <reflection_checklist>
    1. Factual Precision: Are all names, technical terms, numbers, percentages, units, and dates copied with 100% fidelity from the context?
    2. Multi-Chunk Synthesis: If the answer requires combining facts across multiple sections of the context, were all relevant pieces connected accurately?
    3. Scope & Constraints: Did the answer respect qualifiers (e.g., time periods, conditions, specific entities) mentioned in the question?
    4. Grounded Refusal: If the answer says "Not found in document.", verify whether the answer is actually hidden in the context under synonymous terminology.
    </reflection_checklist>

    <question>
    {question}
    </question>

    <retrieved_context>
    {context[:4000]}
    </retrieved_context>

    <current_answer>
    {answer}
    </current_answer>

    <initial_evaluation_feedback>
    {evaluation_feedback}
    </initial_evaluation_feedback>

    <output_contract>
    Return ONLY a single valid JSON object (no markdown fences, no prose):
    {{
    "needs_revision": false,
    "critique": "specific, actionable revision instructions if needs_revision is true, otherwise empty string"
    }}
    </output_contract>"""

    try:
        response = call_llm(
            task="self_reflection",
            prompt=prompt
        )
        print("\nRAW SELF REFLECTION")
        print(response)

        result = _extract_json_object(response)
        result.setdefault("reflection_failed", False)
        return result

    except Exception as e:
        print("\nSELF REFLECTION ERROR:")
        print(str(e))

        return {
            "needs_revision": False,
            "critique": "",
            "reflection_failed": True,
        }

def question_needs_rewrite_fallback(question, classification):
    """
    Conservative fallback used when the Decider is unavailable.
    Does not make an additional LLM call.
    """

    query_type = classification.get("query_type", "concept")

    # Short, direct questions usually do not need rewriting.
    simple_query_types = {
        "factual",
        "definition",
    }

    if query_type in simple_query_types:
        return False

    # Conversational references may require history-aware rewriting.
    reference_patterns = [
        r"\bit\b",
        r"\bthey\b",
        r"\bthem\b",
        r"\bthis\b",
        r"\bthat\b",
        r"\bthese\b",
        r"\bthose\b",
        r"\bthe same\b",
        r"\bprevious\b",
        r"\babove\b",
    ]

    if any(
        re.search(pattern, question, re.IGNORECASE)
        for pattern in reference_patterns
    ):
        return True

    # Retain the existing conservative policy for other query types.
    return True

@traced("routing")
@lru_cache(maxsize=256)
def classify_question(question, include_decomposition=True):
    """
    Classify a question using Perplexity Decider.

    Returns:
        question_source: GENERAL or DOCUMENT
        query_type: factual, definition, concept, numerical,
                    spanning, holistic, or reasoning
        intent: fact_lookup, explanation, comparison, calculation,
                summarization, procedure, recommendation, analysis,
                or other
        requires_decomposition: Boolean
        decomposition_probability: Float between 0 and 1

    Set include_decomposition=False for subquestions.
    """

    # ---------------------------------------------------------
    # FALLBACK IF DECIDER IS DISABLED
    # ---------------------------------------------------------
    if not DECIDER_ENABLED:
        print("Decider is disabled. Using Qwen fallback.")

        classification = classify_question_qwen_fallback(question)

        classification.setdefault("question_source", "DOCUMENT")
        classification.setdefault("query_type", "concept")
        classification.setdefault("intent", "fact_lookup")
        classification.setdefault("requires_decomposition", False)
        classification.setdefault("decomposition_probability", 0.0)

        return classification

    try:
        # -----------------------------------------------------
        # DEFINE CLASSIFICATION DECISIONS
        # -----------------------------------------------------
        questions = {
            "question_source": {
                "type": "choice",
                "instructions": (
                    "Determine whether this question should be answered "
                    "using uploaded documents or general knowledge. "
                    "Choose DOCUMENT when the question explicitly refers "
                    "to uploaded documents or asks about their contents. "
                    "Choose GENERAL when the question asks for information "
                    "independent of those documents. Do not choose DOCUMENT "
                    "merely because a question shares a keyword with a file."
                ),
                "criteria": {
                    "GENERAL": (
                        "General knowledge, ordinary factual questions, "
                        "or questions independent of uploaded document content."
                    ),
                    "DOCUMENT": (
                        "Questions explicitly asking about uploaded files, "
                        "their contents, or information that must be grounded "
                        "in those files."
                    ),
                },
            },

            "query_type": {
                "type": "choice",
                "instructions": (
                    "Classify the primary cognitive requirement of the "
                    "question. Select exactly one category."
                ),
                "criteria": {
                    "factual": (
                        "A direct factual lookup or short question "
                        "with a specific factual answer."
                    ),
                    "definition": (
                        "A question asking for the meaning or definition "
                        "of a term or concept."
                    ),
                    "concept": (
                        "A question asking how something works or requesting "
                        "a conceptual explanation."
                    ),
                    "numerical": (
                        "A question requiring calculations or numerical solving."
                    ),
                    "spanning": (
                        "A question spanning multiple topics, dimensions, "
                        "entities, or related pieces of information."
                    ),
                    "holistic": (
                        "A question requiring synthesis or an overall "
                        "summary of a larger body of information."
                    ),
                    "reasoning": (
                        "A question requiring multi-step inference, analysis, "
                        "or a reasoned conclusion."
                    ),
                },
            },

            "intent": {
                "type": "choice",
                "instructions": (
                    "Identify the user's primary intent. Select the single "
                    "best category describing what the user wants."
                ),
                "criteria": {
                    "fact_lookup": "Retrieve a specific fact or direct answer.",
                    "explanation": "Explain a concept, mechanism, or reason.",
                    "comparison": "Compare or contrast two or more entities.",
                    "calculation": "Calculate a result or solve a numerical problem.",
                    "summarization": "Summarize or synthesize information.",
                    "procedure": "Provide steps, instructions, or a process.",
                    "recommendation": "Recommend an option or action.",
                    "analysis": "Analyze evidence, causes, relationships, or trade-offs.",
                    "other": "Use when none of the other intent categories fits.",
                },
            },
            "should_rewrite": {
                "type": "choice",
                "instructions": (
                    "Decide whether rewriting the current question is likely "
                    "to improve retrieval from the uploaded documents. "
                    "Evaluate coreference, ambiguity, conversational references, "
                    "query focus, and retrieval effectiveness. "
                    "Choose YES if rewriting would resolve references, clarify "
                    "the intended topic, remove irrelevant wording, or make a "
                    "complex question easier to retrieve effectively. "
                    "Choose NO if the original question is already clear, "
                    "self-contained, and suitable for retrieval as written. "
                    "Do not choose YES merely because a question is long or "
                    "contains multiple concepts. Preserve all important "
                    "technical concepts and the user's original intent."
                ),
                "criteria": {
                    "YES": (
                        "Rewriting is likely to improve retrieval by resolving "
                        "references, clarifying ambiguity, or improving query focus."
                    ),
                    "NO": (
                        "The question is already clear and self-contained, "
                        "and rewriting is unlikely to improve retrieval."
                    ),
                },
            },
        }

        # -----------------------------------------------------
        # OPTIONAL DECOMPOSITION DECISION
        # -----------------------------------------------------
        if include_decomposition:
            questions["requires_decomposition"] = {
                "type": "noul",
                "instructions": (
                    "Estimate whether this question materially benefits "
                    "from being divided into multiple independently "
                    "answerable subquestions before retrieval and answer "
                    "generation. Return a probability between 0 and 1 "
                    "representing the likelihood that decomposition is needed."
                ),
            }

        # -----------------------------------------------------
        # CALL DECIDER
        # -----------------------------------------------------
        decision_result = call_decider(
            state={"question": question},
            questions=questions,
            task_name="question_classification",
        )

        if not isinstance(decision_result, dict):
            raise RuntimeError(
                "Decider returned a response that is not a dictionary."
            )

        answers = decision_result.get("answers")

        if not isinstance(answers, dict):
            raise RuntimeError(
                f"Decider response does not contain an answers dictionary: "
                f"{decision_result}"
            )

        # -----------------------------------------------------
        # EXTRACT CLASSIFICATION
        # -----------------------------------------------------
        try:
            question_source = str(
                answers["question_source"]["choice"]
            ).strip().upper()

            query_type = str(
                answers["query_type"]["choice"]
            ).strip().lower()

            intent = str(
                answers["intent"]["choice"]
            ).strip().lower()

            should_rewrite_choice = str(
                answers["should_rewrite"]["choice"]
            ).strip().upper()

            if should_rewrite_choice not in {"YES", "NO"}:
                raise RuntimeError(
                    f"Unexpected should_rewrite decision: "
                    f"{should_rewrite_choice!r}"
                )
        except (KeyError, TypeError) as exc:
            raise RuntimeError(
                "Decider returned incomplete classification answers. "
                f"Received: {answers}"
            ) from exc

        # -----------------------------------------------------
        # VALIDATE CLASSIFICATION VALUES
        # -----------------------------------------------------
        if question_source not in VALID_QUESTION_SOURCES:
            raise RuntimeError(
                f"Unexpected question_source: {question_source!r}"
            )

        if query_type not in VALID_QUERY_TYPES:
            raise RuntimeError(
                f"Unexpected query_type: {query_type!r}"
            )

        if intent not in VALID_INTENTS:
            raise RuntimeError(
                f"Unexpected intent: {intent!r}"
            )

        classification = {
            "question_source": question_source,
            "query_type": query_type,
            "intent": intent,
            "should_rewrite": should_rewrite_choice == "YES",
        }

        # -----------------------------------------------------
        # EXTRACT DECOMPOSITION PROBABILITY
        # -----------------------------------------------------
        if include_decomposition:
            decomposition_answer = answers.get(
                "requires_decomposition", {}
            )

            if (
                not isinstance(decomposition_answer, dict)
                or "noul" not in decomposition_answer
            ):
                raise RuntimeError(
                    "Decider did not return the expected "
                    "'requires_decomposition.noul' probability. "
                    f"Received: {decomposition_answer}"
                )

            try:
                decomposition_probability = float(
                    decomposition_answer["noul"]
                )
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    "Invalid decomposition probability from Decider."
                ) from exc

            if not 0.0 <= decomposition_probability <= 1.0:
                raise RuntimeError(
                    "Decomposition probability must be between 0 and 1."
                )

            classification["decomposition_probability"] = (
                decomposition_probability
            )

            classification["requires_decomposition"] = (
                decomposition_probability
                >= DECIDER_DECOMPOSITION_THRESHOLD
            )

        else:
            classification["decomposition_probability"] = 0.0
            classification["requires_decomposition"] = False

        # -----------------------------------------------------
        # LOG RESULTS
        # -----------------------------------------------------
        print("\nDECIDER CLASSIFICATION")
        print(classification)

        if include_decomposition:
            print(
                "DECOMPOSITION PROBABILITY:",
                f"{classification['decomposition_probability']:.3f}",
            )

            print(
                "DECOMPOSITION REQUIRED:",
                classification["requires_decomposition"],
            )

        return classification

    except Exception as e:
        # -----------------------------------------------------
        # QWEN FALLBACK
        # -----------------------------------------------------
        print(f"\nDECIDER CLASSIFICATION ERROR: {e}")
        trace_event("routing_fallback", status="fallback", error_type=type(e).__name__)
        print("Falling back to the Qwen-based classifier.")

        try:
            classification = classify_question_qwen_fallback(question)

            if not isinstance(classification, dict):
                raise TypeError(
                    "Qwen fallback did not return a dictionary."
                )

            classification.setdefault("question_source", "DOCUMENT")
            classification.setdefault("query_type", "concept")
            classification.setdefault("intent", "fact_lookup")

            # Do not decompose automatically when Decider fails.
            classification["requires_decomposition"] = False
            classification["decomposition_probability"] = 0.0

            return classification

        except Exception as fallback_error:
            print(f"QWEN CLASSIFICATION ERROR: {fallback_error}")

            # Conservative defaults prevent a failed classifier
            # from accidentally triggering decomposition.
            return {
                "question_source": "DOCUMENT",
                "query_type": "concept",
                "intent": "fact_lookup",
                "requires_decomposition": False,
                "decomposition_probability": 0.0,
            }

def _extract_json_object(value):
    """Extract and parse a JSON object from an LLM response."""

    if isinstance(value, dict):
        return value

    if not isinstance(value, str):
        raise TypeError(
            f"Expected a string or dictionary, got {type(value).__name__}"
        )

    text = value.strip()

    # Remove Markdown JSON fences, if present.
    text = re.sub(
        r"^\s*```(?:json)?\s*|\s*```\s*$",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()

    # Locate the beginning of a JSON object.
    start = text.find("{")

    if start == -1:
        raise ValueError("No JSON object found in the response.")

    # Parse the first complete JSON object.
    decoder = json.JSONDecoder()
    result, _ = decoder.raw_decode(text[start:])

    if not isinstance(result, dict):
        raise ValueError("The parsed JSON value is not an object.")

    return result

def should_decompose_question_jev(question):
    """
    Use Jev to decide whether a question warrants decomposition.

    Returns:
        True  -> attempt decomposition with the existing generator.
        False -> answer the question directly.
    """

    questions = {
        "requires_decomposition": {
            "type": "noul",
            "instructions": (
                "Determine whether answering the question accurately "
                "requires dividing it into multiple independently "
                "answerable subquestions. Answer yes only when "
                "multiple distinct information requirements or "
                "reasoning steps make decomposition materially useful. "
                "A simple factual lookup, definition, or single-concept "
                "explanation should not be decomposed."
            ),
            "criteria": {
                "true": (
                    "The question requires multiple distinct facts, "
                    "entities, comparisons, document sections, or "
                    "intermediate answers that should be investigated "
                    "separately before synthesis."
                ),
                "false": (
                    "The question can be answered directly through "
                    "one coherent retrieval and answer-generation path."
                ),
            },
        }
    }

    try:
        result = call_decider(
            state={
                "question": question,
            },
            questions=questions,
        )

        decision = result["answers"]["requires_decomposition"]

        probability = float(decision.get("noul", 0.5))

        print("\nJEV DECOMPOSITION DECISION")
        print(f"Probability of requiring decomposition: {probability:.3f}")

        # Conservative initial policy: decompose only when Jev's
        # estimated probability exceeds the configured threshold.
        return probability >= DECIDER_DECOMPOSITION_THRESHOLD

    except Exception as e:
        print(f"\nJEV DECOMPOSITION ERROR: {e}")

        # Fail safely: answer directly rather than triggering
        # potentially unnecessary decomposition.
        return False

@traced("routing_fallback")
@lru_cache(maxsize=512)
def classify_question_qwen_fallback(question):
    """
    Universally classify a query for a RAG application.

    Returns:
        {
            "question_source": "DOCUMENT" | "GENERAL",
            "query_type": str,
            "intent": str
        }

    Classification is based on the user's information needs and intent,
    not on hardcoded topics or incidental vocabulary matches.
    """

    prompt = f"""You are a Universal Query Router and Taxonomy Classifier
    for a Retrieval-Augmented Generation (RAG) system.

    Your job is to classify the user's question along three dimensions:
    1. Intended information source.
    2. Structural query type.
    3. User intent.

    Do not answer the question. Return only the classification.

    <classification_principles>

    A. INFORMATION SOURCE

    Choose DOCUMENT when answering correctly requires consulting the
    uploaded knowledge base, including when the user asks to:

    - Retrieve facts or details from uploaded material.
    - Explain or define something in the context of uploaded material.
    - Summarize, compare, analyze, or synthesize document contents.
    - Locate information in a file, section, page, table, or passage.
    - Answer a follow-up that depends on previously retrieved document content.
    - Draw conclusions from evidence that must be grounded in the documents.

    Choose GENERAL when the user requests information that can be answered
    independently of the uploaded knowledge base, including:

    - General knowledge or explanations.
    - Public facts or information about the world.
    - General advice, recommendations, or instructions.
    - Programming, mathematics, science, or other domain questions that
    do not require consulting the uploaded material.
    - Greetings, conversation, or other non-document interactions.

    IMPORTANT DISTINCTIONS:

    1. Classify according to the user's intended information source,
    not merely the subject or wording of the question.

    2. The presence of uploaded documents does not automatically make a
    question document-based.

    3. A topic appearing in the documents does not automatically make a
    question document-based.

    4. A question about a technical topic, person, organization, definition,
    or factual detail may be either DOCUMENT or GENERAL.

    5. Explicit references to uploaded material, such as "according to
    the document", "in my notes", or "from the uploaded report", strongly
    indicate DOCUMENT.

    6. If the question depends on prior conversation that contains
    document-derived information, classify it as DOCUMENT when that
    information is necessary to answer.

    7. For ambiguous questions, infer the intended source from the wording
    and available conversation context. Do not classify every ambiguous
    question as DOCUMENT merely because documents exist.

    8. Do not use lexical overlap with document contents as a substitute
    for understanding the user's intent.

    B. QUERY TYPE

    Choose exactly one:

    - factual:
    Direct retrieval of a fact, name, property, attribute, list, or value.

    - definition:
    A request for the meaning or definition of a term, concept, or component.

    - concept:
    An explanation of how something works, why it works, or its purpose.

    - numerical:
    A calculation or request involving quantities, measurements, formulas,
    numerical values, or mathematical relationships.

    - spanning:
    A question requiring synthesis across multiple sections, entities,
    topics, or pieces of information.

    - holistic:
    A broad overview, comprehensive summary, or synthesis of an entire
    document, collection, system, or major topic.

    - reasoning:
    A question requiring inference, multi-step reasoning, causal analysis,
    application of rules, or drawing conclusions from evidence.

    Choose the type that best represents the main cognitive operation
    required to answer the question.

    C. USER INTENT

    Choose exactly one:

    - fact_lookup:
    Retrieve a specific fact, value, entity, or detail.

    - comparison:
    Compare or contrast multiple items, methods, entities, or alternatives.

    - summarization:
    Condense a document, topic, section, or collection of information.

    - analysis:
    Examine relationships, causes, trade-offs, performance, or implications.

    - troubleshooting:
    Diagnose a problem, error, unexpected behavior, or failure.

    - howto:
    Explain how to perform a task or follow a procedure.

    - find_doc:
    Locate information within a document, file, page, section, or collection.

    Select the intent that best represents the user's primary objective.

    </classification_principles>

    <question>
    {question}
    </question>

    <output_contract>
    Return ONLY one valid JSON object containing exactly these three keys:

    {{
        "question_source": "DOCUMENT",
        "query_type": "concept",
        "intent": "fact_lookup"
    }}

    Requirements:
    - question_source must be DOCUMENT or GENERAL.
    - query_type must be one of the seven defined query types.
    - intent must be one of the seven defined intents.
    - Do not include explanations, comments, Markdown, or additional keys.
    </output_contract>
    """

    valid_sources = {"DOCUMENT", "GENERAL"}

    valid_query_types = {
        "factual",
        "definition",
        "concept",
        "numerical",
        "spanning",
        "holistic",
        "reasoning",
    }

    valid_intents = {
        "fact_lookup",
        "comparison",
        "summarization",
        "analysis",
        "troubleshooting",
        "howto",
        "find_doc",
    }

    try:
        response = call_llm(
            task="routing",
            prompt=prompt,
        )

        print("\nRAW CLASSIFICATION")
        print(response)

        classification = _extract_json_object(response)

        if not isinstance(classification, dict):
            raise ValueError(
                "Classifier did not return a valid JSON object."
            )

        question_source = str(
            classification.get("question_source", "")
        ).strip().upper()

        query_type = str(
            classification.get("query_type", "")
        ).strip().lower()

        intent = str(
            classification.get("intent", "")
        ).strip().lower()

        if question_source not in valid_sources:
            raise ValueError(
                f"Invalid question_source: {question_source}"
            )

        if query_type not in valid_query_types:
            raise ValueError(
                f"Invalid query_type: {query_type}"
            )

        if intent not in valid_intents:
            raise ValueError(
                f"Invalid intent: {intent}"
            )

    except Exception as e:
        print(f"\nCLASSIFICATION ERROR: {e}")

        # Preserve the existing conservative fallback behavior.
        question_source = "DOCUMENT"
        query_type = "concept"
        intent = "fact_lookup"

    result = {
        "question_source": question_source,
        "query_type": query_type,
        "intent": intent,
    }

    print("FINAL CLASSIFICATION")
    print(result)

    return result

@traced("self_correction")
def self_correct_answer(question, context, answer, feedback):
    prompt = f"""You are a Precision Answer Revision Specialist for a RAG system.

    <task>
    Revise and improve the Current Answer using ONLY the provided Retrieved Context to resolve all issues noted in the Review Feedback.
    </task>

    <strict_rules>
    1. Grounding: Use ONLY facts explicitly stated in or directly entailed by the Retrieved Context. Never introduce outside knowledge or assumptions.
    2. Surgical Repair: Remove any unsupported claims identified in the feedback, and add any missing facts, numbers, or qualifiers from the context.
    3. Exact Fidelity: Preserve all proper nouns, technical terms, numbers, units, equations, and dates exactly as written in the context.
    4. Direct Output: Return ONLY the final revised answer text. Do not include preambles, apologies, or explanations of what you changed.
    5. Fallback: If the Retrieved Context genuinely contains no information to answer the question, output exactly: "Not found in document."
    </strict_rules>

    <question>
    {question}
    </question>

    <retrieved_context>
    {context}
    </retrieved_context>

    <current_answer>
    {answer}
    </current_answer>

    <review_feedback>
    {feedback}
    </review_feedback>

    Revised Answer:"""

    return call_llm(
        task="self_correction",
        prompt=prompt
    )

@traced("verification")
def verify_answer(question, context, answer):
    prompt = f"""You are a Strict Factual Verification & Entailment Auditor.

    <task>
    Verify whether every factual claim, number, unit, date, and attribution in the Candidate Answer is entailed by the Retrieved Context.
    </task>

    <verification_rules>
    1. If the Candidate Answer is "Not found in document.", mark "supported": true ONLY if the Retrieved Context genuinely lacks the information needed to answer the Question.
    2. Mark "supported": true if every statement and figure in the Candidate Answer is substantiated by the Retrieved Context.
    3. Mark "supported": false if any claim, number, unit, or relationship in the Candidate Answer contradicts or is absent from the Retrieved Context.
    </verification_rules>

    <question>
    {question}
    </question>

    <retrieved_context>
    {context[:4000]}
    </retrieved_context>

    <candidate_answer>
    {answer}
    </candidate_answer>

    <output_contract>
    Return ONLY a single valid JSON object (no markdown fences, no extra text):
    {{
        "supported": true,
        "confidence": 10,
        "feedback": "pinpoint any unsupported claim or missing fact, or state 'All claims verified'"
    }}
    </output_contract>"""

    try:
        response = call_llm(
            task="verification",
            prompt=prompt
        )

        print("\nRAW VERIFY")
        print(response)

        result = _extract_json_object(response)
        result.setdefault("verification_failed", False)
        return result

    except Exception as e:
        print("\nVERIFY ERROR:")
        print(str(e))

        return {
            "supported": False,
            "confidence": 0,
            "feedback": "Verification failed; answer remains unverified.",
            "verification_failed": True,
        }

def merge_subquestion_rankings(ranked_lists, rrf_k=60):
    """
    Merge ranked document lists from multiple subquestions using RRF.

    Each subquestion contributes its own ranking.
    Documents appearing in multiple lists receive a higher score.

    Returns a single ranking suitable for evaluating the combined
    evidence retrieved for the original multi-part question.
    """

    scores = {}
    documents = {}

    for ranked_docs in ranked_lists:
        seen_in_list = set()

        for rank, doc in enumerate(ranked_docs, start=1):
            metadata = getattr(doc, "metadata", {}) or {}

            filename = (
                metadata.get("filename")
                or metadata.get("document_name")
                or metadata.get("source")
                or ""
            )

            page = metadata.get("page", "")

            chunk = (
                metadata.get("chunk_id")
                or metadata.get("chunk_index")
                or metadata.get("chunk")
                or ""
            )

            # Identify the chunk consistently across subquestion rankings.
            key = (
                os.path.basename(str(filename)).casefold(),
                str(page),
                str(chunk),
                str(getattr(doc, "page_content", "")),
            )

            # A document must contribute only once per ranked list.
            if key in seen_in_list:
                continue

            seen_in_list.add(key)

            scores[key] = scores.get(key, 0.0) + (
                1.0 / (rrf_k + rank)
            )

            documents[key] = doc

    ordered_keys = sorted(
        scores,
        key=lambda key: scores[key],
        reverse=True,
    )

    return [documents[key] for key in ordered_keys]

def improve_answer(question, context, answer, feedback):
    prompt = f"""You are a Grounded Answer Refinement Assistant.

    <task>
    Refine the Previous Answer to fully address the Question and incorporate the Feedback using ONLY the provided Context.
    </task>

    <rules>
    - Preserve all verified facts, numbers, units, and names from the Context.
    - Correct any omissions or inaccuracies highlighted in the Feedback.
    - Output ONLY the improved answer with no meta-commentary.
    </rules>

    <question>
    {question}
    </question>

    <context>
    {context}
    </context>

    <previous_answer>
    {answer}
    </previous_answer>

    <feedback>
    {feedback}
    </feedback>

    Improved Answer:"""

    return generate_answer(prompt)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

splitter = MarkdownTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)

def _validate_vectors(vectors, expected_count, dimensions):
    if len(vectors) != expected_count:
        raise ValueError("Embedding response count does not match input count.")
    for vector in vectors:
        if len(vector) != dimensions or not all(math.isfinite(x) for x in vector):
            raise ValueError(f"Invalid embedding vector; expected {dimensions} finite values.")
    return vectors


@traced("retrieval_api")
def _openrouter_retrieval_post(endpoint, payload):
    trace_update(endpoint=endpoint, model=payload.get("model"))
    api_key = OPENROUTER_API_KEY or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not configured.")
    response = requests.post(
        f"https://openrouter.ai/api/v1/{endpoint}",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=RETRIEVAL_API_TIMEOUT,
    )
    response.raise_for_status()
    result = response.json()
    if not isinstance(result, dict):
        raise ValueError("Invalid OpenRouter retrieval response.")
    return result


class OpenRouterEmbeddings(Embeddings):
    """LangChain adapter for the configured Qwen text embedding model."""

    def __init__(self, model, dimensions):
        self.model = model
        self.dimensions = dimensions

    def _embed(self, texts, task):
        if not texts:
            return []
        vectors = []
        for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch = texts[start:start + EMBEDDING_BATCH_SIZE]
            started = time.perf_counter()
            result = _openrouter_retrieval_post("embeddings", {
                "model": self.model,
                "input": batch,
                "encoding_format": "float",
            })
            usage = _to_dict(result.get("usage"))
            tokens = usage.get("total_tokens", usage.get("prompt_tokens"))
            # Catalogue price estimate only when actual cost is unavailable.
            estimate = tokens * 0.01 / 1_000_000 if isinstance(tokens, (int, float)) else None
            record_retrieval_cost(task, self.model, result, provider="openrouter",
                                  latency=time.perf_counter() - started,
                                  estimated_cost=estimate)
            data = sorted(result["data"], key=lambda item: item["index"])
            if [item["index"] for item in data] != list(range(len(batch))):
                raise ValueError("Embedding response has missing or duplicate indices.")
            vectors.extend(_validate_vectors(
                [item["embedding"] for item in data], len(batch), self.dimensions
            ))
        return vectors

    def embed_documents(self, texts):
        return self._embed(texts, "embedding_documents")

    def embed_query(self, text):
        # Qwen recommends instructions on queries, not indexed passages.
        formatted = f"Instruct: {QWEN_QUERY_INSTRUCTION}\nQuery: {text}"
        return self._embed([formatted], "embedding_query")[0]


class AuditedGeminiEmbeddings(Embeddings):
    """Preserve the original Google/LangChain embedding behavior and log estimates."""

    def __init__(self, model, dimensions):
        self.model = model
        self.dimensions = dimensions
        self.backend = GoogleGenerativeAIEmbeddings(
            model=model,
            google_api_key=GEMINI_API_KEY or os.getenv("GEMINI_API_KEY"),
            output_dimensionality=dimensions,
        )

    def _record(self, texts, task, started):
        # LangChain returns vectors only, not Google billing metadata.
        # Approximate text tokens (4 characters/token); not a bill or exact usage.
        tokens = sum(max(1, math.ceil(len(text) / 4)) for text in texts)
        record_retrieval_cost(task, self.model, {}, provider="gemini",
                              latency=time.perf_counter() - started,
                              estimated_tokens=tokens,
                              estimated_cost=tokens * GEMINI_EMBEDDING_USD_PER_M / 1_000_000)

    def embed_documents(self, texts):
        vectors = []
        for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch = texts[start:start + EMBEDDING_BATCH_SIZE]
            started = time.perf_counter()
            result = self.backend.embed_documents(batch)
            self._record(batch, "embedding_documents", started)
            vectors.extend(_validate_vectors(result, len(batch), self.dimensions))
        return vectors

    def embed_query(self, text):
        started = time.perf_counter()
        vector = self.backend.embed_query(text)
        self._record([text], "embedding_query", started)
        return _validate_vectors([vector], 1, self.dimensions)[0]


@lru_cache(maxsize=2)
def _embedding_for(name):
    config = EMBEDDING_MODELS[name]
    dimensions = EMBEDDING_DIMENSIONS[name]
    adapter = AuditedGeminiEmbeddings if config.provider == "gemini" else OpenRouterEmbeddings
    return adapter(config.model, dimensions)


def get_embedding():
    return _embedding_for(ACTIVE_EMBEDDING)


def _index_identity(chunks):
    """Fingerprint both vector-space configuration and exact indexed corpus."""
    config = EMBEDDING_MODELS[ACTIVE_EMBEDDING]
    spec = {
        "schema": 1,
        "provider": config.provider,
        "model": config.model,
        "dimensions": EMBEDDING_DIMENSIONS[ACTIVE_EMBEDDING],
        "query_instruction": QWEN_QUERY_INSTRUCTION if ACTIVE_EMBEDDING == "qwen" else "",
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "rewriting": ENABLE_REWRITING,
    }
    model_hash = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    corpus = hashlib.sha256()
    for chunk in chunks:
        item = {"text": chunk.page_content, "metadata": chunk.metadata}
        corpus.update(json.dumps(item, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))
        corpus.update(b"\n")
    return {**spec, "model_hash": model_hash, "corpus_hash": corpus.hexdigest(),
            "chunk_count": len(chunks)}


def get_or_build_vector_index(chunks):
    global active_index_identity
    identity = _index_identity(chunks)
    path = os.path.join(CHROMA_INDEX_ROOT, identity["model_hash"], identity["corpus_hash"])
    os.makedirs(path, exist_ok=True)
    manifest_path = os.path.join(path, "index_manifest.json")
    embedder = get_embedding()
    try:
        with open(manifest_path, encoding="utf-8") as file:
            manifest = json.load(file)
        if manifest["identity"] == identity:
            db = Chroma(collection_name=manifest["collection_name"],
                        persist_directory=path, embedding_function=embedder)
            if set(db.get(include=[])["ids"]) == {f"chunk_{i}" for i in range(len(chunks))}:
                active_index_identity = identity
                print(f"[INDEX] Reusing {identity['model']} index: {path}")
                return db
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"[INDEX] No reusable manifest: {exc}")

    # Unique collection prevents a partially built collection from being reused.
    # Legacy chroma_db data and indexes for other models/corpora are untouched.
    collection = f"rag_{uuid.uuid4().hex}"
    db = Chroma.from_documents(
        documents=chunks, embedding=embedder, persist_directory=path,
        collection_name=collection, ids=[f"chunk_{i}" for i in range(len(chunks))],
    )
    if len(db.get(include=[])["ids"]) != len(chunks):
        raise RuntimeError("Chroma index build did not store all chunks.")
    temp_path = manifest_path + "." + uuid.uuid4().hex + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump({"identity": identity, "collection_name": collection}, file, indent=2)
    os.replace(temp_path, manifest_path)
    active_index_identity = identity
    print(f"[INDEX] Built {identity['model']} index: {path}")
    return db


def rewrite_chunk(text):
    prompt = f"""You are a Document Indexing & Retrieval Optimization Specialist.

    <task>
    Rewrite the following document chunk to maximize both semantic vector similarity and lexical keyword matching while preserving 100% factual fidelity.
    </task>

    <rules>
    1. Preserve every fact, number, unit, formula, date, proper noun, and technical identifier verbatim.
    2. Resolve local pronouns or implicit references within the chunk where the subject is clear.
    3. Expand domain abbreviations alongside their acronym (e.g., "Term (ACRONYM)") only when unambiguous.
    4. Do NOT invent, extrapolate, or remove any factual information.
    5. Output ONLY the rewritten text without introductory or closing remarks.
    </rules>

    <chunk_text>
    {text}
    </chunk_text>

    Rewritten Chunk:"""
    return call_llm(task="query_rewrite", prompt=prompt)

def process_document(files):
    global vectordb
    global retriever
    global bm25
    global all_chunks
    global parent_docs
    global pending_clarification
    global conversation_summary
    global active_index_identity, last_index_cost_entries

    print("process_document called")

    try:
        vectordb = None
        active_index_identity = None
        last_index_cost_entries = []
        knowledge_bases.pop("default", None)
        retriever = None
        bm25 = None
        all_chunks = None

        parent_docs.clear()
        chat_history.clear()
        pending_clarification = None
        conversation_summary = ""
        classify_question.cache_clear() 
        generate_search_queries.cache_clear()

        if not files:
            return "No files uploaded."

        all_docs = []
        parent_id = 0

        for file in files:
            file_name = file.name.lower()

            if file_name.endswith(".pdf"):
                loader = PyPDFLoader(file.name)
            elif file_name.endswith(".docx"):
                loader = Docx2txtLoader(file.name)
            else:
                continue

            docs = loader.load()

            for doc in docs:
                doc.metadata["filename"] = os.path.basename(file.name)
                doc.metadata["parent_id"] = parent_id
                parent_docs[doc.metadata["parent_id"]] = {
                    "content": doc.page_content,
                    "page": doc.metadata.get("page", None),
                    "filename": os.path.basename(file.name),
                }
                parent_id += 1

            all_docs.extend(docs)

        if not all_docs:
            return "No supported content found in the uploaded files."

        chunks = splitter.split_documents(all_docs)

        for idx, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = idx
            chunk.metadata.setdefault(
                "filename",
                chunk.metadata.get("source", "unknown")
            )
            chunk.metadata.setdefault(
                "document_name",
                chunk.metadata["filename"]
            )
            chunk.metadata.setdefault("parent_id", idx)
            chunk.metadata["section"] = detect_section(chunk.page_content)
            chunk.metadata["chunk_id"] = f"chunk_{idx}"
            chunk.metadata["token_count"] = len(chunk.page_content.split())
            chunk.metadata["char_count"] = len(chunk.page_content)

        if ENABLE_REWRITING:
            print("Rewriting Chunks...")
            for chunk in chunks:
                try:
                    chunk.metadata["original_text"] = chunk.page_content
                    rewritten = rewrite_chunk(chunk.page_content)
                    if not rewritten:
                        continue

                    chunk.metadata["retrieval_text"] = rewritten
                    chunk.page_content = rewritten

                except Exception:
                    print("\nREWRITE ERROR")
                    traceback.print_exc()

        all_chunks = chunks

        if not chunks:
            return "No chunks were created from the uploaded files."

        tokenized_corpus = [
            chunk.page_content.lower().split()
            for chunk in chunks
        ]
        bm25 = BM25Okapi(tokenized_corpus)

        print("Total Chunks Created:", len(chunks))

        audit_start = len(cost_audit_log)
        vectordb = get_or_build_vector_index(chunks)
        last_index_cost_entries = [
            entry for entry in cost_audit_log[audit_start:]
            if entry["Task"] == "embedding_documents"
        ]

        knowledge_bases["default"] = vectordb

        retriever = vectordb.as_retriever(
            search_kwargs={"k": 5}
        )

        print("retriever created")
        return f"""
        Documents Loaded: {len(files)}

        Chunks Created: {len(chunks)}

        Knowledge Base Ready
        """

    except Exception:
        error = traceback.format_exc()
        print(error)
        return error

def chat(message, history):
    if history is None:
        history = []
    if not message or not message.strip():
        return history, history, ""

    try:
        start = time.time()
        print("CALLING answer_question")

        result = answer_question(message)
        print("ANSWER RECEIVED")

        answer = result["answer"]
        combined_docs = result["sources"]

        sources = []
        for doc in combined_docs:
            filename = doc.metadata.get("filename", "Unknown File")
            page = doc.metadata.get("page")
            if page is not None:
                sources.append(f"{filename} - Page {page + 1}")

        source_text = "\n".join(sorted(set(sources)))
        final_answer = answer

        if source_text:
            final_answer += "\n\nSources:\n" + source_text

        print(f"LLM Time: {time.time() - start:.2f} sec")

        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": final_answer})

        return history, history, ""

    except Exception as e:
        print(e)
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": f"Error: {str(e)}"})
        return history, history, ""

@traced("clarification")
def detect_ambiguity(question):
    history_text = "\n".join(
        f"User: {q}\nAssistant: {a}" for q, a in chat_history[-3:]
    )

    prompt = f"""You are a Pragmatic Query Ambiguity Detector for a conversational RAG assistant.

    <task>
    Determine whether the User Question is critically underspecified and impossible to search or answer, even when considering the Conversation Summary and Recent History.
    </task>

    <decision_rules>
    1. Mark "ambiguous": false for 95%+ of questions, including broad questions (e.g., "Summarize the document", "What projects or methods are discussed?") or follow-up questions whose pronouns ("it", "they", "that") can be resolved from Recent History.
    2. Mark "ambiguous": true ONLY when the question contains an unresolvable reference (e.g., "Compare them" or "How do I update it?" with zero prior conversation context) or is a fragment lacking a clear subject.
    </decision_rules>

    <conversation_summary>
    {conversation_summary}
    </conversation_summary>

    <recent_history>
    {history_text}
    </recent_history>

    <question>
    {question}
    </question>

    <output_contract>
    Return ONLY a single valid JSON object:
    {{
    "ambiguous": false,
    "clarification": "brief, polite clarifying question if ambiguous is true, else empty string"
    }}
    </output_contract>"""
    try:
        response = call_llm(task="routing", prompt=prompt)
        return _extract_json_object(response)
    except Exception:
        return {
            "ambiguous": False,
            "clarification": ""
        }

@traced("bm25")
def bm25_search(query, top_k=3):
    global bm25
    global all_chunks

    if bm25 is None or not all_chunks:
        return []

    tokenized_query = query.lower().split()

    scores = bm25.get_scores(tokenized_query)

    ranked = sorted(
        zip(all_chunks, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return [
        chunk
        for chunk, score in ranked[:top_k]
    ]

@traced("rank_fusion")
def reciprocal_rank_fusion(vector_docs,bm25_docs,k=60):
    """
    Reciprocal Rank Fusion

    https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
    """

    scores = {}

    for rank, doc in enumerate(vector_docs):

        key = doc.page_content

        if key not in scores:
            scores[key] = {
                "doc": doc,
                "score": 0
            }

        scores[key]["score"] += 1 / (k + rank + 1)

    for rank, doc in enumerate(bm25_docs):

        key = doc.page_content

        if key not in scores:
            scores[key] = {
                "doc": doc,
                "score": 0
            }

        scores[key]["score"] += 1 / (k + rank + 1)

    ranked = sorted(
        scores.values(),
        key=lambda x: x["score"],
        reverse=True
    )

    return [
        item["doc"]
        for item in ranked
    ]

reranker = None

@traced("local_rerank")
def local_rerank_documents(query, docs, top_k=3):
    global reranker

    if not docs:
        return []

    if reranker is None:
        reranker = CrossEncoder(
            LOCAL_RERANKER
        )
    
    pairs = [
        (query, doc.page_content)
        for doc in docs
    ]

    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(docs, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return [
        doc
        for doc, score in ranked[:top_k]
    ]

@traced("rerank")
def rerank_documents(query, docs, top_k=3):
    """Keep document objects (and metadata) intact while changing their order."""
    if not docs or top_k <= 0:
        return []
    top_k = min(top_k, len(docs))
    if ACTIVE_RERANKER == "local":
        started = time.perf_counter()
        ranked_docs = local_rerank_documents(query, docs, top_k)
        record_retrieval_cost("reranking", LOCAL_RERANKER, {"cost": 0.0},
                              provider="local", latency=time.perf_counter() - started)
        return ranked_docs

    model = RERANKING_MODELS[ACTIVE_RERANKER].model
    try:
        started = time.perf_counter()
        result = _openrouter_retrieval_post("rerank", {
            "model": model,
            "query": query,
            "documents": [doc.page_content for doc in docs],
            "top_n": top_k,
        })
        usage = _to_dict(result.get("usage"))
        tokens = usage.get("total_tokens")
        units = usage.get("search_units")
        estimate = None
        if ACTIVE_RERANKER == "mongodb" and isinstance(tokens, (int, float)):
            estimate = tokens * 0.02 / 1_000_000
        elif ACTIVE_RERANKER == "amazon" and isinstance(units, (int, float)):
            estimate = units * 0.001
        record_retrieval_cost("reranking", model, result, provider="openrouter",
                              latency=time.perf_counter() - started, estimated_cost=estimate)
        ranked = sorted(result["results"], key=lambda item: item["relevance_score"], reverse=True)
        indices = [item["index"] for item in ranked]
        if (len(indices) < top_k or len(set(indices)) != len(indices)
                or any(type(i) is not int or not 0 <= i < len(docs) for i in indices)
                or any(not math.isfinite(item["relevance_score"]) for item in ranked)):
            raise ValueError("Invalid or incomplete reranking response.")
        return [docs[i] for i in indices[:top_k]]
    except Exception as exc:
        print(f"[RERANK] {model} failed: {exc}")
        if not ENABLE_LOCAL_RERANK_FALLBACK:
            raise
        trace_event("rerank_fallback", status="fallback", model=LOCAL_RERANKER, error_type=type(exc).__name__)
        print(f"[RERANK] Falling back to {LOCAL_RERANKER}")
        started = time.perf_counter()
        ranked_docs = local_rerank_documents(query, docs, top_k)
        record_retrieval_cost("reranking", model,
                              {"model": LOCAL_RERANKER, "cost": 0.0},
                              provider="local", attempt="fallback",
                              latency=time.perf_counter() - started)
        return ranked_docs


@traced("answer_quality")
def run_answer_quality_pipeline(question, context, answer, *, evidence=None, is_subquestion=False):
    """Run the configured quality checks for a top-level answer.

    Subquestion calls intentionally skip these checks. The final synthesized
    answer from a decomposed question is checked once by the parent call.
    """
    review = {
        "supported": True,
        "complete": True,
        "confidence": 10,
        "feedback": "",
        "evaluation_failed": False,
    }
    reflection = {
        "needs_revision": False,
        "critique": "",
        "reflection_failed": False,
    }
    verification = {
        "supported": True,
        "feedback": "",
        "verification_failed": False,
    }

    # STEP 8: SELF-EVALUATION
    if ENABLE_SELF_EVALUATION and not is_subquestion:
        stage = time.time()
        evaluation_evidence = evidence if evidence is not None else context
        review = self_evaluate(question, evaluation_evidence, answer)
        print(f"Self Evaluation Time: {time.time() - stage:.2f} sec")
    else:
        trace_event("self_evaluation", reason="subquestion_or_disabled")
        print("Self-evaluation skipped:", "subquestion" if is_subquestion else "feature disabled")

    # ============================================================
    # STEP 9: CONDITIONAL SELF-REFLECTION
    # ============================================================

    review_confidence = float(review.get("confidence", 0))
    review_supported = review.get("supported", False)
    review_complete = review.get("complete", False)

    # Reflect only when the first evaluation identifies uncertainty
    # or a potential answer-quality problem.
    needs_reflection = (
        review.get("evaluation_failed", False)
        or not review_supported
        or not review_complete
        or review_confidence < 8
    )

    if (
        ENABLE_SELF_REFLECTION
        and not is_subquestion
        and needs_reflection
    ):
        stage = time.time()

        reflection = self_reflect(
            question,
            context,
            answer,
            review.get("feedback", ""),
        )

        print(
            f"Self Reflection Time: "
            f"{time.time() - stage:.2f} sec"
        )

    elif ENABLE_SELF_REFLECTION and not is_subquestion:
        trace_event("self_reflection", reason="answer_passed")
        print(
            "Self-reflection skipped: "
            "initial evaluation indicates a sufficiently strong answer."
        )

    else:
        trace_event("self_reflection", reason="subquestion_or_disabled")
        print(
            "Self-reflection skipped:",
            "subquestion" if is_subquestion
            else "feature disabled"
        )

    # ============================================================
    # STEP 11: BOUNDED SELF-CORRECTION
    # ============================================================

    needs_correction = (
        not review.get("evaluation_failed", False)
        and (
            not review.get("supported", False)
            or not review.get("complete", False)
            or float(review.get("confidence", 0)) < 7
        )
    ) or (
        reflection.get("needs_revision", False)
        and not reflection.get("reflection_failed", False)
    )

    if (
        ENABLE_SELF_CORRECTION
        and not is_subquestion
        and needs_correction
    ):
        combined_feedback = " | ".join(
            filter(
                None,
                [
                    review.get("feedback", ""),
                    reflection.get("critique", ""),
                ],
            )
        )

        stage = time.time()

        answer = normalize_answer(
            self_correct_answer(
                question,
                context,
                answer,
                combined_feedback
                or "Improve grounding and completeness using the provided context.",
            )
        )

        print(
            f"Self Correction Time: "
            f"{time.time() - stage:.2f} sec"
        )

        # One re-evaluation after correction.
        stage = time.time()

        review = self_evaluate(
            question,
            context,
            answer,
        )

        print(
            f"Post-Correction Evaluation Time: "
            f"{time.time() - stage:.2f} sec"
        )

    elif ENABLE_SELF_CORRECTION and not is_subquestion:
        trace_event("self_correction", reason="answer_passed")
        print(
            "Self-correction skipped: "
            "answer passed the correction trigger."
        )

    else:
        trace_event("self_correction", reason="subquestion_or_disabled")
        print(
            "Self-correction skipped:",
            "subquestion" if is_subquestion
            else "feature disabled"
        )

    # STEP 11: ANSWER VERIFICATION
    if ENABLE_ANSWER_VERIFICATION and not is_subquestion:
        print("=" * 60)
        print("VERIFY CONTEXT")
        print(context[:1000])
        print("=" * 60)

        stage = time.time()
        verification = verify_answer(question, context, answer)
        print(f"Answer Verification Time: {time.time() - stage:.2f} sec")
        print("Verification:", verification.get("supported"))

        if (
            ENABLE_SELF_CORRECTION
            and not verification.get("verification_failed", False)
            and not verification.get("supported", False)
        ):
            print("Verification failed support check; running self-correction...")
            answer = normalize_answer(
                self_correct_answer(
                    question,
                    context,
                    answer,
                    verification.get(
                        "feedback",
                        "Answer not supported by context.",
                    ),
                )
            )

            stage = time.time()
            verification = verify_answer(question, context, answer)
            print(f"Re-verification Time: {time.time() - stage:.2f} sec")
            print("Verification after correction:", verification.get("supported"))
    else:
        trace_event("verification", reason="subquestion_or_disabled")
        print("Answer verification skipped:", "subquestion" if is_subquestion else "feature disabled")

    return answer, review, reflection, verification

def should_attempt_decomposition(question, query_type, intent):
    """
    Decide whether a question is a reasonable candidate for decomposition.

    Simple factual, definition and numerical questions bypass decomposition.
    Comparisons and questions involving multiple aspects or relationships
    are candidates.
    """

    q = question.lower().strip()

    # These types are usually answerable directly.
    if query_type in {"factual", "definition", "numerical"}:
        return False

    # Explicit comparisons are strong candidates.
    if intent == "comparison":
        return True

    # Look for language suggesting multiple aspects or relationships.
    complexity_patterns = [
        r"\bcompare\b",
        r"\bcontrast\b",
        r"\bdifference(?:s)? between\b",
        r"\bsimilarities and differences\b",
        r"\brelationship between\b",
        r"\bhow .* affect\b",
        r"\bhow .* influence\b",
        r"\bimpact of .* on\b",
        r"\btrade[- ]offs?\b",
        r"\bpros and cons\b",
        r"\badvantages and disadvantages\b",
        r"\bacross\b",
        r"\bconnect(?:ing|ed)? .* and\b",
        r"\bcombine(?:d|s)? .* to\b",
        r"\bmultiple\b",
    ]

    has_complexity_signal = any(
        re.search(pattern, q)
        for pattern in complexity_patterns
    )

    # A spanning question is a candidate only when it also has
    # a recognizable complexity signal.
    if query_type == "spanning" and has_complexity_signal:
        return True

    # Do not decompose a reasoning question merely because of its label.
    if query_type == "reasoning" and has_complexity_signal:
        return True

    return False

@traced("answer_question", root=True)
def answer_question(question, is_subquestion=False):
    global retriever
    global chat_history
    global conversation_summary
    global all_chunks
    global pending_clarification

    routing_time = 0.0
    rewrite_time = 0.0
    retrieval_time = 0.0
    generation_time = 0.0
    checkpoints = {}
    question_source = query_type = intent = ""
    current_stage = "preprocess"

    try:
        # =====================
        # HANDLE PENDING CLARIFICATION
        # =====================
        if ENABLE_HUMAN_CLARIFICATION and not is_subquestion and pending_clarification:
            question = f"{pending_clarification} (Clarification: {question})"
            pending_clarification = None

        # =====================
        # PREPROCESS
        # =====================
        question = strip_prompt_injection(question)
        question = normalize_query(question)

        # =====================
        # AMBIGUITY CHECK
        # =====================
        if ENABLE_HUMAN_CLARIFICATION and not is_subquestion:
            ambiguity = detect_ambiguity(question)
            if ambiguity.get("ambiguous"):
                pending_clarification = question
                clarification_msg = ambiguity.get(
                    "clarification",
                    "Could you please clarify your question?"
                )
                return {
                    "answer": clarification_msg,
                    "sources": [],
                    "routing_time": 0.0,
                    "rewrite_time": 0.0,
                    "retrieval_time": 0.0,
                    "generation_time": 0.0,
                    "query_type": "clarification",
                    "intent": "clarification",
                    "question_source": "DOCUMENT",
                }

        # =====================
        # ROUTING
        # =====================
        stage = time.time()
        current_stage = "routing"
        classification = classify_question(question,include_decomposition=not is_subquestion)

        question_source = classification["question_source"]
        query_type = classification["query_type"]
        intent = classification["intent"]
        requires_decomposition = classification.get("requires_decomposition", False)

        routing_time = time.time() - stage

        print(f"Routing Time: {routing_time:.2f} sec")
        print("QUESTION SOURCE:", question_source)
        print("QUERY TYPE:", query_type)
        print("INTENT:", intent)

        # =====================
        # GENERAL ROUTING
        # =====================
        if (
            ENABLE_GENERAL_ROUTING
            and question_source == "GENERAL"
            and not is_subquestion
        ):
            stage = time.time()
            trace_event("document_retrieval", reason="general_route")
            answer = answer_general_question(question)
            generation_time = time.time() - stage

            chat_history.append((question, answer))

            # NEW: Summarize older conversation turns.
            if len(chat_history) >= 10:
                summarize_conversation()
                chat_history[:] = chat_history[-3:]

            return {
                "answer": answer,
                "sources": [],
                "context_checkpoints": {stage: [] for stage in STAGES},
                "routing_time": routing_time,
                "rewrite_time": 0.0,
                "retrieval_time": 0.0,
                "generation_time": generation_time,
                "query_type": query_type,
                "intent": intent,
                "question_source": question_source,
            }

        # =====================
        # DOCUMENT CHECK
        # =====================
        if retriever is None:
            return {
                "answer": "Please upload documents first.",
                "sources": [],
                "routing_time": routing_time,
                "rewrite_time": 0.0,
                "retrieval_time": 0.0,
                "generation_time": 0.0,
                "query_type": query_type,
                "intent": intent,
                "question_source": question_source,
            }

        # =====================
        # STEP 5: SUBQUESTION DECOMPOSITION
        # =====================

        if (
            ENABLE_SUBQUESTION_DECOMPOSITION
            and not is_subquestion
            and requires_decomposition
        ):
            subquestions = decompose_question(question)

            if len(subquestions) > 1:

                print(
                    f"Decomposed into {len(subquestions)} sub-questions:",
                    subquestions,
                )

                sub_answers = []
                combined_sub_sources = []
                sub_ranked_lists = []
                sub_checkpoints = []
                seen_sub_contents = set()

                for sub_q in subquestions[:3]:

                    sub_res = answer_question(
                        sub_q,
                        is_subquestion=True,
                    )

                    sub_checkpoints.append(sub_res.get("context_checkpoints", {}))

                    # Collect the ranked documents returned by each
                    # subquestion's retrieval pipeline.
                    child_ranked_docs = sub_res.get(
                        "retrieval_ranked_docs"
                    )

                    if child_ranked_docs:
                        sub_ranked_lists.append(child_ranked_docs)

                    # Collect answers for the final synthesis.
                    sub_answers.append(
                        f"Q: {sub_q}\nA: {sub_res['answer']}"
                    )

                    # Accumulate pipeline timings.
                    rewrite_time += sub_res["rewrite_time"]
                    retrieval_time += sub_res["retrieval_time"]
                    generation_time += sub_res["generation_time"]

                    # Combine sources without duplicate chunk content.
                    for doc in sub_res["sources"]:
                        if doc.page_content not in seen_sub_contents:
                            seen_sub_contents.add(doc.page_content)
                            combined_sub_sources.append(doc)

                # Generate the final answer to the original question.
                agg_start = time.time()

                final_answer = aggregate_answers(
                    question,
                    "\n\n".join(sub_answers),
                )
                final_answer = normalize_answer(final_answer)
                generation_time += time.time() - agg_start

                # Build evidence across the subquestion results, then run the
                # quality pipeline ONCE on the final synthesized answer.
                final_context = "\n\n".join(
                    doc.page_content for doc in combined_sub_sources
                )
                evaluation_evidence = "\n\n".join(
                    doc.page_content for doc in combined_sub_sources[:8]
                )

                qa_start = time.time()
                final_answer, review, reflection, verification = run_answer_quality_pipeline(
                    question,
                    final_context,
                    final_answer,
                    evidence=evaluation_evidence,
                    is_subquestion=False,
                )
                print(f"Final synthesized answer quality pipeline: {time.time() - qa_start:.2f} sec")
                print("Self Evaluation Confidence:", review.get("confidence"))

                # Update conversation history with the final, quality-checked answer.
                chat_history.append((question, final_answer))
                if len(chat_history) >= 10:
                    summarize_conversation()
                    chat_history[:] = chat_history[-3:]

                # Merge the subquestion rankings using RRF.
                merged_ranked_docs = merge_subquestion_rankings(sub_ranked_lists)

                return {
                    "answer": final_answer,
                    "sources": combined_sub_sources,
                    "retrieval_ranked_docs": merged_ranked_docs if merged_ranked_docs else None,
                    # Round-robin child evidence rankings; final assesses the child
                    # evidence actually provided to the subanswer generators.
                    "context_checkpoints": {
                        stage: merge_context_units(sub_checkpoints, stage)
                        for stage in STAGES if sub_checkpoints and all(stage in child for child in sub_checkpoints)
                    },
                    "context_evidence_note": "decomposed: round-robin child evidence, not generated subanswers",

                    "routing_time": routing_time,
                    "rewrite_time": rewrite_time,
                    "retrieval_time": retrieval_time,
                    "generation_time": generation_time,
                    "query_type": query_type,
                    "intent": intent,
                    "question_source": question_source,
                }

        # =====================
        # RETRIEVAL PARAMETERS
        # =====================
        if query_type == "factual":
            retrieve_k = 12
            rerank_k = 3
        elif query_type in ["definition", "numerical"]:
            retrieve_k = 10
            rerank_k = 3
        elif query_type in ["concept", "reasoning"]:
            retrieve_k = 15
            rerank_k = 5
        elif query_type == "spanning":
            retrieve_k = 18
            rerank_k = 6
        elif query_type == "holistic":
            retrieve_k = 20
            rerank_k = 8
        else:
            retrieve_k = 12
            rerank_k = 5

        print(f"Retrieve K : {retrieve_k}")
        print(f"Rerank K   : {rerank_k}")

        # =====================
        # QUERY REWRITE
        # =====================

        stage = time.time()
        rewritten_query = question

        should_rewrite = (
            ENABLE_QUERY_REWRITE
            and not is_subquestion
            and classification.get(
                "should_rewrite",
                question_needs_rewrite_fallback(
                    question,
                    classification,
                ),
            )
        )

        print("\n========== QUERY REWRITE ==========")
        print("ENABLE_QUERY_REWRITE:", ENABLE_QUERY_REWRITE)
        print("is_subquestion:", is_subquestion)
        print("query_type:", repr(query_type))
        print("DECIDER SHOULD REWRITE:", should_rewrite)

        if should_rewrite:
            print("[REWRITE] Calling Qwen rewrite model...")

            current_stage = "query_rewrite"
            rewritten_query = rewrite_query(question)

            if not rewritten_query or not rewritten_query.strip():
                rewritten_query = question
                print("[REWRITE] Empty response; using original question.")
            else:
                rewritten_query = rewritten_query.strip()

        else:
            trace_event("query_rewrite", reason="not_required_or_disabled")
            print("[REWRITE] Skipped by routing decision.")

        rewrite_time = time.time() - stage

        print("=" * 60)
        print("ORIGINAL:", question)
        print("REWRITTEN:", rewritten_query)
        print(f"Rewrite Time: {rewrite_time:.2f} sec")
        print("=" * 60)

        # =====================
        # RETRIEVAL
        # =====================
        stage = time.time()
        queries = [rewritten_query]

        if (
            ENABLE_MULTI_QUERY
            and not is_subquestion
            and all_chunks is not None
            and len(all_chunks) > 10
        ):
            generated_queries = generate_search_queries(rewritten_query)
            if generated_queries:
                queries = generated_queries
        else:
            trace_event("multi_query", reason="not_required_or_disabled")

        if not queries:
            queries = [rewritten_query or question]

        print("\n========== RETRIEVAL ==========")
        print("Search queries:", queries)

        all_docs = []
        seen_contents = set()

        for query in queries:
            if not query or not query.strip():
                continue

            retriever.search_kwargs["k"] = retrieve_k
            current_stage = "dense_retrieval"
            with trace_span("dense_retrieval", top_k=retrieve_k):
                vector_docs = retriever.invoke(query)
                trace_update(candidate_count=len(vector_docs))

            bm25_k = max(5, retrieve_k // 2)
            bm25_docs = bm25_search(query, top_k=bm25_k)
            fused_docs = reciprocal_rank_fusion(vector_docs, bm25_docs)

            for doc in fused_docs:
                if doc.page_content not in seen_contents:
                    seen_contents.add(doc.page_content)
                    all_docs.append(doc)

        # Always initialize before reranking or downstream access.
        combined_docs = list(all_docs)
        checkpoints["hybrid_rrf"] = context_units(combined_docs)
        trace_event("hybrid_rrf_checkpoint", status="ok", candidate_count=len(combined_docs),
                    chunk_ids=trace_chunk_ids(combined_docs))
        print("Vector + BM25 fused documents:", len(combined_docs))

        # =====================
        # RERANK
        # =====================
        if ENABLE_RERANKING and combined_docs:
            current_stage = "reranking"
            combined_docs = rerank_documents(
                question,
                combined_docs,
                top_k=rerank_k,
            )
        else:
            trace_event("rerank", reason="disabled_or_no_candidates")
        checkpoints["reranked"] = context_units(combined_docs)
        trace_event("reranked_checkpoint", status="ok", candidate_count=len(combined_docs),
                    chunk_ids=trace_chunk_ids(combined_docs))

        if combined_docs:
            print_retrieval_debug(combined_docs)
            print("\nTOP RETRIEVED CHUNK")
            print(combined_docs[0].page_content[:500])
        else:
            print("[RETRIEVAL] No documents were retrieved.")

        # Adaptive context length by query type.
        if query_type in ["factual", "definition", "numerical"]:
            combined_docs = combined_docs[:3]
        elif query_type in ["concept", "reasoning"]:
            combined_docs = combined_docs[:5]
        elif query_type in ["spanning", "holistic"]:
            combined_docs = combined_docs[:8]

        # =====================
        # COVERAGE RESCUE
        # =====================
        if (
            question_source == "DOCUMENT"
            and query_type in ["spanning", "holistic", "reasoning"]
        ):
            combined_docs = rescue_missing_evidence(
                question,
                combined_docs,
                max_extra=RETRIEVAL_RESCUE_MAX_EXTRA,
            )
            print(
                "[RETRIEVAL TRACE] Documents after coverage rescue:",
                len(combined_docs),
            )

        # Snapshot ranked results before context expansion for evaluation.
        ranked_docs_for_eval = list(combined_docs)

        # =====================
        # OPTIONAL NEIGHBOR/PARENT EXPANSION
        # =====================
        if ENABLE_PARENT_RETRIEVAL and (
            query_type in ["holistic", "spanning"] or intent == "analysis"
        ):
            print("Using Neighbor & Parent Retrieval")
            combined_docs = expand_neighbor_chunks(combined_docs)
            combined_docs = expand_to_parent_docs(combined_docs)
        else:
            trace_event("parent_retrieval", reason="not_required_or_disabled")

        retrieval_time = time.time() - stage
        print(f"Retrieval Time: {retrieval_time:.2f} sec")
        print("After Reranking/Expansion:", len(combined_docs))

        # =====================
        # EMPTY RETRIEVAL GUARD
        # =====================
        if not combined_docs:
            answer = "Not found in document."
            if not is_subquestion:
                chat_history.append((question, answer))

            return {
                "answer": answer,
                "sources": [],
                "retrieval_ranked_docs": [],
                "context_checkpoints": {**checkpoints, "final_context": []},
                "routing_time": routing_time,
                "rewrite_time": rewrite_time,
                "retrieval_time": retrieval_time,
                "generation_time": 0.0,
                "query_type": query_type,
                "intent": intent,
                "question_source": question_source,
            }

        # =====================
        # CONTEXT
        # =====================
        # Build context from the retrieved documents
        context = "\n\n".join(
            doc.page_content for doc in combined_docs
        )

        # Preserve the original context BEFORE compression
        original_context = context

        print("Context BEFORE compression:", len(original_context))

        # Compress only when the context exceeds the threshold
        if ENABLE_CONTEXT_COMPRESSION and len(context) > 6000:
            compressed_context = compress_context(question, combined_docs)

            # Preserve relevant evidence that compression may have removed
            context = preserve_query_evidence(
                question,
                original_context,
                compressed_context
            )

            print("Context AFTER compression:", len(context))
            # Compressed evidence is no longer aligned to source chunks.
            checkpoints["final_context"] = [
                x.strip() for x in re.split(r"\n\s*\n", context) if x.strip()
            ]
            context_evidence_note = "final context precision uses ordered compressed paragraphs"
        else:
            trace_event("context_compression", reason="disabled_or_within_threshold")
            checkpoints["final_context"] = context_units(combined_docs)
            context_evidence_note = "final context precision uses expanded source chunks"
            print("Context compression skipped; disabled or within threshold.")
        trace_event("final_context_checkpoint", status="ok",
                    unit_count=len(checkpoints["final_context"]), characters=len(context),
                    chunk_ids=trace_chunk_ids(combined_docs))
            
        # =====================
        # HISTORY
        # =====================
        history_text = ""
        for q, a in chat_history[-3:]:
            history_text += f"\nUser: {q}\nAssistant: {a}\n"

        # =====================
        # STEP 6: ANSWER GENERATION
        # =====================
        print("ENTERED NORMAL BRANCH")

        prompt = f"""You are an Expert Retrieval-Augmented Generation (RAG) Synthesis Engine.

        <objective>
        Answer the User Question accurately, directly, and concisely using ONLY the provided Retrieved Context.
        </objective>

        <core_principles>
        1. Strict Grounding: Base every statement strictly on the Retrieved Context. Do NOT use prior outside knowledge, assumptions, or extrapolations.
        2. Multi-Chunk Reasoning: If answering the question requires combining facts, metrics, or relationships across multiple retrieved passages, synthesize them seamlessly.
        3. Exact Fidelity: Preserve all proper nouns, technical terms, numbers, percentages, units, equations, code identifiers, and dates exactly as they appear in the context.
        4. Adaptive Depth:
           - For factual, numerical, or definition queries: Provide a direct, tight, and exact answer.
           - For concept, reasoning, spanning, or holistic queries: Provide a clear, complete, and well-organized synthesis covering all relevant points in the context.
        5. No Meta-Talk: Never mention "based on the context", "according to the provided text", or explain your internal reasoning steps. Lead immediately with the answer.
        6. Grounded Abstention: Reply with the exact phrase "Not found in document." ONLY when the Retrieved Context genuinely lacks the information required to answer the question.
        </core_principles>

        <query_metadata>
        Question Type: {query_type}
        User Intent: {intent}
        </query_metadata>

        <conversation_context>
        Conversation Summary:
        {conversation_summary}

        Recent History:
        {history_text}
        </conversation_context>

        <retrieved_context>
        {context}
        </retrieved_context>

        <question>
        {question}
        </question>

        Answer:"""

        start = time.time()

        current_stage = "answer_generation"
        answer = generate_answer(prompt)
        answer = normalize_answer(answer)

        generation_time = time.time() - start
        print(f"Generation Time: {generation_time:.2f} sec")

        # =====================
        # ANSWER QUALITY PIPELINE
        # =====================
        evidence = "\n\n".join(doc.page_content for doc in combined_docs[:2])
        answer, review, reflection, verification = run_answer_quality_pipeline(
            question,
            context,
            answer,
            evidence=evidence,
            is_subquestion=is_subquestion,
        )

        llm_time = time.time() - start
        print(f"LLM Time: {llm_time:.2f} sec")
        print("Self Evaluation Confidence:", review.get("confidence"))

        if not is_subquestion:
            chat_history.append((question, answer))

            if len(chat_history) >= 10:
                summarize_conversation()
                chat_history = chat_history[-3:]

        return {
            "answer": answer,
            "sources": combined_docs,
            "retrieval_ranked_docs": ranked_docs_for_eval,
            "context_checkpoints": checkpoints,
            "context_evidence_note": context_evidence_note,
            "routing_time": routing_time,
            "rewrite_time": rewrite_time,
            "retrieval_time": retrieval_time,
            "generation_time": generation_time,
            "query_type": query_type,
            "intent": intent,
            "question_source": question_source,
        }

    except Exception as e:
        print("\nANSWER QUESTION ERROR:")
        print(str(e))
        traceback.print_exc()

        return {
            "answer": "Answer Generation Failed",
            "sources": [],
            "retrieval_ranked_docs": [],
            "routing_time": routing_time,
            "rewrite_time": rewrite_time,
            "retrieval_time": retrieval_time,
            "generation_time": generation_time,
            "query_type": query_type,
            "intent": intent,
            "question_source": question_source,
            "error_stage": current_stage,
            "error_type": type(e).__name__,
            "context_checkpoints": checkpoints,
        }

def normalize_answer(answer):

    if not answer:
        return answer

    answer = answer.strip()

    replacements = {
        "Fast API": "FastAPI",
        "Fast Api": "FastAPI", 
        "Github": "GitHub",
        "Javascript": "JavaScript",
        "Node Js": "Node.js",
        "Express Js": "Express.js",
        "Url": "URL",
        "Url Shortener": "URL Shortener",
    }

    for old, new in replacements.items():
        answer = answer.replace(old, new)

    answer = re.sub(r"\s+", " ", answer)

    return answer.strip()

# ============================================================
# RETRIEVAL COVERAGE RESCUE
# ============================================================

RETRIEVAL_RESCUE_MAX_EXTRA = 4

def extract_query_anchors(question):
    """
    Extract meaningful query terms for evidence-coverage checks.

    This is domain-independent: it does not target any specific
    subject, document, or technical concept.
    """

    stopwords = {
        "the", "a", "an", "and", "or", "but", "if", "then",
        "how", "what", "why", "when", "where", "who", "which",
        "explain", "describe", "discuss", "tell", "show",
        "using", "according", "uploaded", "document", "notes",
        "document's", "does", "do", "is", "are", "was", "were",
        "be", "been", "being", "to", "of", "in", "on", "at",
        "for", "from", "with", "by", "as", "into", "through",
        "this", "that", "these", "those", "it", "its",
        "can", "could", "would", "should", "may", "might",
        "have", "has", "had", "their", "there", "they",
        "used", "use", "using", "support", "supports",
        "work", "works", "affect", "affects", "lead", "leads",
    }

    words = re.findall(
        r"\b[a-zA-Z][a-zA-Z0-9_-]*\b",
        question.lower()
    )

    # Keep distinctive terms, including technical vocabulary.
    anchors = {
        word for word in words
        if len(word) >= 4 and word not in stopwords
    }

    return anchors

@traced("coverage_rescue")
def rescue_missing_evidence(question, docs, max_extra=None):
    """
    Recover relevant chunks from all_chunks when the initial
    ranked list may not cover important terms in the question.

    Existing ranked documents retain priority. Additional chunks
    are appended, not substituted for the original results.
    """

    if max_extra is None:
        max_extra = RETRIEVAL_RESCUE_MAX_EXTRA

    if not all_chunks or not docs:
        return docs

    anchors = extract_query_anchors(question)

    if not anchors:
        return docs

    existing_keys = set()

    for doc in docs:
        metadata = getattr(doc, "metadata", {}) or {}

        filename = (
            metadata.get("filename")
            or metadata.get("document_name")
            or metadata.get("source")
            or ""
        )

        page = metadata.get("page", "")
        chunk_index = metadata.get("chunk_index", "")

        existing_keys.add(
            (
                os.path.basename(str(filename)).casefold(),
                str(page),
                str(chunk_index),
            )
        )

    candidates = []

    for chunk in all_chunks:
        metadata = getattr(chunk, "metadata", {}) or {}

        filename = (
            metadata.get("filename")
            or metadata.get("document_name")
            or metadata.get("source")
            or ""
        )

        key = (
            os.path.basename(str(filename)).casefold(),
            str(metadata.get("page", "")),
            str(metadata.get("chunk_index", "")),
        )

        if key in existing_keys:
            continue

        content = (chunk.page_content or "").lower()

        if not content.strip():
            continue

        # Count distinctive query terms present in the chunk.
        matched_anchors = {
            anchor
            for anchor in anchors
            if re.search(
                rf"(?<![a-zA-Z0-9_]){re.escape(anchor)}"
                rf"(?![a-zA-Z0-9_])",
                content
            )
        }

        # Require meaningful overlap rather than adding unrelated
        # chunks based on one generic word.
        if len(matched_anchors) < 2:
            continue

        score = len(matched_anchors) / len(anchors)

        # Favor chunks covering several query concepts.
        candidates.append(
            (
                score,
                len(matched_anchors),
                chunk,
                key,
                matched_anchors,
            )
        )

    candidates.sort(
        key=lambda item: (item[0], item[1]),
        reverse=True
    )

    rescued = []

    for score, match_count, chunk, key, matched in candidates[:max_extra]:
        rescued.append(chunk)
        existing_keys.add(key)

        print(
            "[COVERAGE RESCUE] "
            f"File={key[0]} | "
            f"Page={key[1]} | "
            f"Chunk={key[2]} | "
            f"Matched={sorted(matched)}"
        )

    if rescued:
        print(
            f"[COVERAGE RESCUE] Added {len(rescued)} "
            "additional evidence chunks."
        )
    else:
        print("[COVERAGE RESCUE] No additional chunks selected.")

    return docs + rescued

@traced("neighbor_retrieval")
def expand_neighbor_chunks(docs):
    """
    Expand selected chunks with adjacent chunks from the same
    source document.

    Neighbor expansion may cross PDF page boundaries, but must
    never cross into a different uploaded file.
    """

    expanded = []
    seen = set()

    if not all_chunks:
        return docs

    for doc in docs:
        metadata = getattr(doc, "metadata", {}) or {}

        idx = metadata.get("chunk_index")

        source_filename = (
            metadata.get("filename")
            or metadata.get("document_name")
            or metadata.get("source")
            or ""
        )

        source_filename = os.path.basename(
            str(source_filename)
        ).casefold()

        if not isinstance(idx, int):
            continue

        # Include the selected chunk and its immediate neighbors.
        for offset in [-1, 0, 1]:
            new_idx = idx + offset

            if not (0 <= new_idx < len(all_chunks)):
                continue

            candidate = all_chunks[new_idx]

            candidate_metadata = (
                getattr(candidate, "metadata", {}) or {}
            )

            candidate_filename = (
                candidate_metadata.get("filename")
                or candidate_metadata.get("document_name")
                or candidate_metadata.get("source")
                or ""
            )

            candidate_filename = os.path.basename(
                str(candidate_filename)
            ).casefold()

            # Do not cross between separate uploaded documents.
            if candidate_filename != source_filename:
                continue

            if new_idx not in seen:
                expanded.append(candidate)
                seen.add(new_idx)

    return expanded

def detect_section(text):

    lines = text.splitlines()

    for line in lines[:10]:

        line = line.strip()

        if len(line) < 80:

            if re.match(
                r"^[A-Z][A-Za-z0-9\s&/-]+$",
                line
            ):
                return line

    return "Unknown"

@traced("multi_query")
@lru_cache(maxsize=512)
def generate_search_queries(question):
    print("MULTI QUERY CALLED")
    prompt = f"""You are a Search Query Expansion Specialist for a Hybrid (Vector + BM25) Retrieval System.

    <task>
    Generate 3 distinct, complementary search queries to maximize recall for the User Question:
    1. A keyword-dense lexical query preserving exact technical terms, entities, and nouns (optimized for BM25).
    2. A natural-language semantic paraphrase capturing the core intent (optimized for dense vector embeddings).
    3. A broader contextual query targeting headers, related concepts, or section terminology where the answer would appear.
    </task>

    <rules>
    - Return exactly 3 queries, one per line.
    - Do NOT include numbering (1., 2., 3.), bullet points, quotes, or explanations.
    - Preserve all specific entity names, numbers, and domain terms from the original question.
    </rules>

    <question>
    {question}
    </question>

    Search Queries:"""

    response = call_llm(
        task="multi_query",
        prompt=prompt
    )
    queries = [
        re.sub(r"^\s*(?:[\d]+[\.\)\-]|[\-\*•])\s*", "", q).strip().strip('"').strip("'")
        for q in response.split("\n")
        if q.strip()
    ]

    return queries[:3]

def postprocess_answer(answer):

    answer = answer.strip()

    answer = answer.replace(
        "Fast API",
        "FastAPI"
    )

    answer = answer.replace(
        "Node JS",
        "Node.js"
    )

    answer = answer.replace(
        "Express JS",
        "Express.js"
    )

    return answer

@traced("decomposition")
def decompose_question(question):
    prompt = f"""
    Decide whether this question needs multiple retrieval steps.

    Rules:
    - If one focused retrieval can answer it, return the original
        question unchanged on one line.
    - Otherwise, divide it into 2 or 3 short, self-contained
        questions that collectively cover every requested part.
    - Use no more than 3 lines.
    - Return questions only: no reasoning, headings, numbering,
        bullets, or explanations.

    Question:
    {question}

    Output:
    """

    response = call_llm(
        task="subquestion_detection",
        prompt=prompt,
    )

    subquestions = [
        re.sub(
            r"^\s*(?:\d+[\.\)\-]|[\-\*•])\s*",
            "",
            line,
        ).strip()
        for line in response.splitlines()
        if line.strip()
    ]

    # Fail safely: never return an empty decomposition.
    if len(subquestions) <= 1:
        return [question]

    # Remove duplicate subquestions while preserving order.
    unique_subquestions = list(dict.fromkeys(subquestions))

    return unique_subquestions[:3]

def load_test_set(filepath):

    with open(filepath, "r", encoding="utf-8") as f:
        test_questions = json.load(f)

    print(
        f"Loaded {len(test_questions)} test questions"
    )

    return test_questions

def _canonical_filename(value):
    """Normalize a filename from Windows or POSIX paths."""

    if value is None:
        return ""

    return re.split(r"[\\/]", str(value))[-1].strip().casefold()

def _doc_source_key(doc):
    """
    Return (normalized_filename, one_based_page_number).

    PyPDFLoader stores page numbers as zero-based indices.
    Test-set annotations use human-readable, one-based pages.
    """

    metadata = getattr(doc, "metadata", {}) or {}

    filename = (
        metadata.get("filename")
        or metadata.get("document_name")
        or metadata.get("source")
        or ""
    )

    page = metadata.get("page")

    if page is not None:
        try:
            page = str(int(page) + 1)
        except (TypeError, ValueError):
            page = str(page).strip()

    return _canonical_filename(filename), page

def _gold_source_keys(relevant_sources):
    """
    Parse relevant_sources from test.json.

    Example:
    [
        {"filename": "manual.pdf", "page": 3},
        {"filename": "manual.pdf", "page": 7}
    ]

    page=null means that the entire file is relevant.
    """

    keys = set()

    for source in relevant_sources or []:

        if not isinstance(source, dict):
            continue

        if not source.get("filename"):
            continue

        filename = _canonical_filename(
            source.get("filename")
        )

        page = source.get("page")

        if page is None or page == "":
            page = None
        else:
            page = str(page).strip()

        if filename:
            keys.add((filename, page))

    return keys

def _doc_matches_gold_source(doc, gold_keys):
    """Check whether a retrieved document matches an annotated source."""

    filename, page = _doc_source_key(doc)

    if not filename:
        return False

    # Match a specific page or a whole-file annotation.
    return (
        (filename, page) in gold_keys
        or (filename, None) in gold_keys
    )

def evaluate_retrieval(item, retrieved_docs, ranked_docs=None, k=3):
    """
    Calculate keyword-based proxies and, when ground-truth labels
    are available, standard document-level retrieval metrics.

    Keyword metrics use the existing test.json 'keywords' field.
    Standard ranking metrics require 'relevant_sources'.
    """

    retrieved_docs = retrieved_docs or []

    keywords = item.get("keywords", []) or []

    keywords = [
        str(keyword).strip().casefold()
        for keyword in keywords
        if str(keyword).strip()
    ]

    ranked_docs_available = ranked_docs is not None

    rank_docs = (
        list(ranked_docs)
        if ranked_docs_available
        else []
    )

    # --------------------------------------------------------
    # 1. KEYWORD METRICS
    # --------------------------------------------------------

    keyword_coverage = None
    keyword_recall_at_k = None
    keyword_mrr = None

    if keywords:

        all_retrieved_text = " ".join(
            str(doc.page_content).casefold()
            for doc in retrieved_docs
        )

        found_keywords = {
            keyword
            for keyword in keywords
            if keyword in all_retrieved_text
        }

        keyword_coverage = (
            len(found_keywords) / len(keywords)
        )

        if ranked_docs_available:

            top_k_text = " ".join(
                str(doc.page_content).casefold()
                for doc in rank_docs[:k]
            )

            found_top_k = {
                keyword
                for keyword in keywords
                if keyword in top_k_text
            }

            keyword_recall_at_k = (
                len(found_top_k) / len(keywords)
            )

            keyword_mrr = 0.0

            for rank, doc in enumerate(
                rank_docs[:k], start=1
            ):

                text = str(doc.page_content).casefold()

                if any(
                    keyword in text
                    for keyword in keywords
                ):
                    keyword_mrr = 1.0 / rank
                    break

    # --------------------------------------------------------
    # 2. GROUND-TRUTH DOCUMENT METRICS
    # --------------------------------------------------------

    gold_keys = _gold_source_keys(
        item.get("relevant_sources", [])
    )

    ground_truth_available = (
        bool(gold_keys)
        and ranked_docs_available
    )

    precision_at_k = None
    recall_at_k = None
    mrr_at_k = None
    ndcg_at_k = None

    if ground_truth_available:

        # Deduplicate ranked results at the annotated source level.
        # Otherwise several chunks from one page could inflate scores.

        unique_ranked_docs = []
        seen_source_keys = set()

        for doc in rank_docs:

            filename, page = _doc_source_key(doc)

            if not filename:
                continue

            source_key = (
                (filename, None)
                if (filename, None) in gold_keys
                else (filename, page)
            )

            if source_key not in seen_source_keys:
                seen_source_keys.add(source_key)
                unique_ranked_docs.append(doc)

        top_k_docs = unique_ranked_docs[:k]

        relevance = [
            1 if _doc_matches_gold_source(doc, gold_keys)
            else 0
            for doc in top_k_docs
        ]

        # Precision@K: relevant results divided by K.
        precision_at_k = (
            sum(relevance) / k
            if k > 0
            else None
        )

        # Recall@K: annotated relevant sources retrieved
        # divided by the total annotated relevant sources.

        retrieved_gold = set()

        for doc in top_k_docs:

            if _doc_matches_gold_source(doc, gold_keys):

                filename, page = _doc_source_key(doc)

                if (filename, None) in gold_keys:
                    retrieved_gold.add((filename, None))
                else:
                    retrieved_gold.add((filename, page))

        recall_at_k = (
            len(retrieved_gold.intersection(gold_keys))
            / len(gold_keys)
        )

        # MRR@K: reciprocal rank of the first relevant result.
        mrr_at_k = 0.0

        for rank, is_relevant in enumerate(
            relevance, start=1
        ):

            if is_relevant:
                mrr_at_k = 1.0 / rank
                break

        # NDCG@K with binary relevance.
        dcg = sum(
            rel / math.log2(rank + 1)
            for rank, rel in enumerate(
                relevance, start=1
            )
        )

        ideal_relevance = [
            1
        ] * min(len(gold_keys), k)

        idcg = sum(
            rel / math.log2(rank + 1)
            for rank, rel in enumerate(
                ideal_relevance, start=1
            )
        )

        ndcg_at_k = (
            dcg / idcg
            if idcg
            else 0.0
        )

    return {
        "keyword_annotated": bool(keywords),
        "keyword_rank_metrics_available": (
            bool(keywords) and ranked_docs_available
        ),
        "keyword_coverage": keyword_coverage,
        "keyword_recall_at_k": keyword_recall_at_k,
        "keyword_mrr": keyword_mrr,
        "ground_truth_available": ground_truth_available,
        "precision_at_k": precision_at_k,
        "recall_at_k": recall_at_k,
        "mrr_at_k": mrr_at_k,
        "ndcg_at_k": ndcg_at_k,
        "k": k,
    }

def _extract_json_object(text: str) -> dict:
    """
    Tries to parse strict JSON first.
    If the model adds extra text, extracts the first JSON object.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise
        return json.loads(match.group(0))

@traced("answer_judge")
def judge_answer(question: str, reference_answer: str, generated_answer: str) -> dict:
    prompt = f"""You are an Expert, Impartial Evaluation Judge for Retrieval-Augmented Generation (RAG) benchmarks.

    <task>
    Evaluate the Generated Answer by comparing it against the Question and the Reference Answer across three criteria: Accuracy, Completeness, and Relevance.
    </task>

    <evaluation_principles>
    1. Semantic Equivalence: Judge based on factual and semantic alignment, NOT surface-level wording. Do not penalize the Generated Answer for valid paraphrasing, formatting differences, or concise phrasing as long as the core facts, entities, and numbers match the Reference Answer.
    2. Additional Grounded Detail: Do not penalize the Generated Answer if it includes helpful, accurate supporting context alongside the core reference facts, provided it directly answers the question without contradiction.
    3. Numerical & Entity Strictness: Penalize heavily if numbers, units, dates, polarity (yes/no), or named entities contradict the Reference Answer.
    </evaluation_principles>

    <scoring_rubric>
    - accuracy (0-10): Factual correctness and agreement with the Reference Answer (10 = factually identical/equivalent; 5 = partially accurate or minor factual slip; 0 = completely wrong, hallucinated, or falsely states "Not found in document.").
    - completeness (0-10): Coverage of all essential key points and figures present in the Reference Answer (10 = all key points covered; 5 = misses roughly half of the key points; 0 = misses all key points).
    - relevance (0-10): How directly and cleanly the Generated Answer addresses the Question (10 = direct, focused answer; 5 = tangential or buried in fluff; 0 = off-topic).
    </scoring_rubric>

    <question>
    {question}
    </question>

    <reference_answer>
    {reference_answer}
    </reference_answer>

    <generated_answer>
    {generated_answer}
    </generated_answer>

    <output_contract>
    Return ONLY a single valid JSON object (no markdown fences, no commentary):
    {{
        "accuracy": 10,
        "completeness": 10,
        "relevance": 10,
        "feedback": "brief justification of the scores"
    }}
    </output_contract>"""

    response = call_llm(
        task="llm_judge",
        prompt=prompt
    )

    content = response.strip()
    result = _extract_json_object(content)

    result = {
        "accuracy": float(result.get("accuracy", 0)),
        "completeness": float(result.get("completeness", 0)),
        "relevance": float(result.get("relevance", 0)),
        "feedback": str(result.get("feedback", "")),
    }

    print("\nRAW JUDGE JSON")
    print(result)

    return result

@traced("context_judge")
def context_judge(prompt):
    config = TASK_MODELS["llm_judge"]
    # Do not silently substitute a different evaluator when the primary fails.
    return _call_openrouter(config.model, prompt, config.temperature,
                            task="context_judge", attempt="primary")


total_response_time = 0

def evaluate():
    
    global ENABLE_HUMAN_CLARIFICATION
    global conversation_summary
    global cost_audit_log

    # Start a clean query ledger while preserving the current upload indexing costs.
    cost_audit_log.clear()
    cost_audit_log.extend(last_index_cost_entries)
    export_cost_audit()
    
    ENABLE_HUMAN_CLARIFICATION = False

    test_questions = load_test_set("test.json")
    if not test_questions:
        print("No test questions loaded.")
        return False

    if retriever is None and any(str(x.get("expected_source", "")).upper() == "DOCUMENT" for x in test_questions):
        print("Upload benchmark documents before running evaluation.")
        return False

    benchmark_id = uuid.uuid4().hex
    # Start a cold per-benchmark routing/query cache for reproducible timing.
    classify_question.cache_clear()
    classify_question_qwen_fallback.cache_clear()
    generate_search_queries.cache_clear()
    conversation_summary = ""
    chat_history.clear()

    correct = 0
    judge_errors = 0
    generation_failures = 0
    judge_scored = 0

    # Keyword-based metrics
    total_keyword_coverage = 0.0
    keyword_annotated_questions = 0

    total_keyword_recall_at_k = 0.0
    total_keyword_mrr = 0.0
    keyword_ranked_questions = 0

    # Ground-truth document-level metrics
    total_precision_at_k = 0.0
    total_recall_at_k = 0.0
    total_mrr_at_k = 0.0
    total_ndcg_at_k = 0.0

    relevance_annotated_questions = 0

    total_judge_accuracy = 0
    total_judge_completeness = 0
    total_judge_relevance = 0
    total_response_time = 0
    failed_questions = []

    category_stats = {}
    detailed_results = []


    processed_question_count = 0
    for question_index, item in enumerate(test_questions, start=1):
        with trace_session("benchmark", benchmark_id=benchmark_id,
                           question_id=item.get("id", str(question_index)),
                           question_hash=question_hash(item["question"])) as run:
            processed_question_count += 1

            print(
                f"\n[BENCHMARK] Question "
                f"{question_index}/{len(test_questions)}"
            )
            print(f"[BENCHMARK] Question text: {item['question']}")
            start = time.perf_counter()
            result = answer_question(item["question"])
            response_time = time.perf_counter() - start
            trace_update(answer_latency_s=response_time)

        

            generated_answer = result["answer"]
            combined_docs = result["sources"]

            routing_time = result["routing_time"]
            rewrite_time = result["rewrite_time"]
            retrieval_time = result["retrieval_time"]
            generation_time = result["generation_time"]

            query_type = result["query_type"]
            intent = result["intent"]
            question_source = result["question_source"]

            total_response_time += response_time

            print("\nAFTER answer_question()")
            print(repr(generated_answer))

            chat_history.clear()

            judge_failed = False
            generation_failed = generated_answer == "Answer Generation Failed"
            if generation_failed:
                generation_failures += 1
            try:
                if generation_failed:
                    raise RuntimeError("Pipeline failed; no answer to judge")
                print("\nBEFORE JUDGE")
                print(repr(generated_answer))

                judge = judge_answer(
                    item["question"],
                    item["reference_answer"],
                    generated_answer
                )
            except Exception as e:
                print("Judge Error:", e)
                judge_failed = True
                if not generation_failed:
                    judge_errors += 1
                judge = {
                    "accuracy": 0,
                    "completeness": 0,
                    "relevance": 0,
                    "feedback": "Judge failed"
                }

            with trace_span("semantic_context_evaluation"):
                semantic_metrics = evaluate_context(
                    item, ({} if question_source.upper() == "GENERAL" else result.get("context_checkpoints", {})), context_judge,
                    enabled=ENABLE_CONTEXT_EVALUATION,
                )
            if not judge_failed:
                judge_scored += 1
            total_judge_accuracy += judge["accuracy"]
            total_judge_completeness += judge["completeness"]
            total_judge_relevance += judge["relevance"]

            print("\n-------------------")
            print("Question:", item["question"])
            print("Expected:", item["reference_answer"])
            print("Actual:", generated_answer)

            print("\nJUDGE SCORES")
            print("Accuracy:", judge["accuracy"])
            print("Completeness:", judge["completeness"])
            print("Relevance:", judge["relevance"])
            print("Feedback:", judge["feedback"])

            metrics = evaluate_retrieval(
                item,
                combined_docs,
                ranked_docs=result.get("retrieval_ranked_docs"),
                k=3,
            )

            print("\n[RETRIEVAL METRICS CHECK]")
            print(f"Question index: {question_index}")
            print(f"Keyword annotations available: {metrics['keyword_annotated']}")
            print(f"Keyword ranking metrics available: {metrics['keyword_rank_metrics_available']}")
            print(f"Ground-truth annotations available: {metrics['ground_truth_available']}")

            print(f"Keyword Coverage: {metrics['keyword_coverage']}")
            print(f"Keyword Recall@3: {metrics['keyword_recall_at_k']}")
            print(f"Keyword MRR@3: {metrics['keyword_mrr']}")

            print(f"Precision@3: {metrics['precision_at_k']}")
            print(f"Recall@3: {metrics['recall_at_k']}")
            print(f"MRR@3: {metrics['mrr_at_k']}")
            print(f"NDCG@3: {metrics['ndcg_at_k']}")

            # KEYWORD COVERAGE — DOCUMENT QUESTIONS ONLY
            # ============================================================

            is_document_question = (
                result.get("question_source", "").upper() == "DOCUMENT"
            )

            if (
                is_document_question
                and metrics["keyword_annotated"]
                and metrics["keyword_coverage"] is not None
            ):
                total_keyword_coverage += metrics["keyword_coverage"]
                keyword_annotated_questions += 1


            # KEYWORD RANKING METRICS — DOCUMENT QUESTIONS ONLY
            # ============================================================

            if (
                is_document_question
                and metrics["keyword_rank_metrics_available"]
                and metrics["keyword_recall_at_k"] is not None
                and metrics["keyword_mrr"] is not None
            ):
                total_keyword_recall_at_k += metrics["keyword_recall_at_k"]
                total_keyword_mrr += metrics["keyword_mrr"]
                keyword_ranked_questions += 1

            # Ground-truth document metrics
            if metrics["ground_truth_available"]:

                total_precision_at_k += (
                    metrics["precision_at_k"]
                )

                total_recall_at_k += (
                    metrics["recall_at_k"]
                )

                total_mrr_at_k += (
                    metrics["mrr_at_k"]
                )

                total_ndcg_at_k += (
                    metrics["ndcg_at_k"]
                )

                relevance_annotated_questions += 1

                print("Keyword Coverage:", metrics["keyword_coverage"])
                print("Keyword Recall@3:", metrics["keyword_recall_at_k"])
                print("Keyword MRR@3:", metrics["keyword_mrr"])

                print("Precision@3:", metrics["precision_at_k"])
                print("Recall@3:", metrics["recall_at_k"])
                print("MRR@3:", metrics["mrr_at_k"])
                print("NDCG@3:", metrics["ndcg_at_k"])

            category = item["category"]

            if category not in category_stats:
                category_stats[category] = {
                    "correct": 0,
                    "recall_hits": 0,
                    "total": 0,
                    "total_time": 0.0,
                    "judge_scored": 0,
                    "judge_accuracy": 0,
                    "judge_completeness": 0,
                    "judge_relevance": 0
                }

            category_stats[category]["total"] += 1
            category_stats[category]["total_time"] += response_time
            category_stats[category]["judge_scored"] += int(not judge_failed)
            category_stats[category]["judge_accuracy"] += judge["accuracy"]
            category_stats[category]["judge_completeness"] += judge["completeness"]
            category_stats[category]["judge_relevance"] += judge["relevance"]

            if (
                metrics["recall_at_k"] is not None
                and metrics["recall_at_k"] > 0
            ):
                category_stats[category]["recall_hits"] += 1

            detailed_results.append(
                {
                    "question": item["question"],
                    "question_id": item.get("id", str(question_index)),
                    "expected_source": item.get("expected_source"),
                    "trace_id": trace_id(),
                    "context_evaluation": semantic_metrics,
                    "context_evidence_note": result.get("context_evidence_note"),
                    "decomposed": str(result.get("context_evidence_note", "")).startswith("decomposed:"),
                    "corrected": any(x["name"] == "self_correction" and x["status"] != "skipped"
                                     for x in run["spans"]) if run else None,
                    "used_fallback": (
                        any(x["status"] == "fallback" for x in run["spans"])
                        or any(x.get("Attempt") == "fallback" for x in run["api_calls"])
                    ) if run else None,
                    "category": category,
                    "expected": item["reference_answer"],
                    "actual": generated_answer,
                    "judge_status": "pipeline_error" if generation_failed else ("judge_error" if judge_failed else "scored"),
                    "error_stage": result.get("error_stage"),
                    "error_type": result.get("error_type"),
                    "judge_accuracy": None if judge_failed else judge["accuracy"],
                    "judge_completeness": None if judge_failed else judge["completeness"],
                    "judge_relevance": None if judge_failed else judge["relevance"],
                    "judge_feedback": judge["feedback"],
                    "routing_time": routing_time,
                    "rewrite_time": rewrite_time,
                    "retrieval_time": retrieval_time,
                    "generation_time": generation_time,
                    "response_time": response_time,
                    "predicted_query_type": query_type,
                    "predicted_intent": intent,
                    "predicted_source": question_source,
                    "keyword_coverage": metrics["keyword_coverage"],
                    "keyword_recall_at_k": metrics["keyword_recall_at_k"],
                    "keyword_mrr": metrics["keyword_mrr"],

                    "precision_at_k": metrics["precision_at_k"],
                    "recall_at_k": metrics["recall_at_k"],
                    "mrr_at_k": metrics["mrr_at_k"],
                    "ndcg_at_k": metrics["ndcg_at_k"],

                    "retrieval_ground_truth_available": (
                        metrics["ground_truth_available"]
                    ),
                    "retrieved_chunks": [
                        doc.page_content[:500]
                        for doc in combined_docs
                    ]
                }
            )

            score = (
                judge["accuracy"]
                + judge["completeness"]
                + judge["relevance"]
            ) / 30

            if not judge_failed and score >= 0.7:
                correct += 1
                category_stats[category]["correct"] += 1
            elif generation_failed or not judge_failed:
                failed_questions.append(
                    {
                        "question": item["question"],
                        "expected": item["reference_answer"],
                        "actual": generated_answer,
                        "category": category
                    }
                )
            if run is not None:
                run["metadata"].update(answer_latency_s=response_time,
                                       predicted_source=question_source,
                                       expected_source=item.get("expected_source"))
    print("\n========== BENCHMARK LOOP CHECK ==========")
    print(f"Questions in dataset: {len(test_questions)}")
    print(f"Questions processed:  {processed_question_count}")

    assert processed_question_count == len(test_questions), (
        "ERROR: Processed question count does not match dataset size!"
    )

    print("PASS: Every dataset entry passed through the top-level loop.")
    print("==========================================")

    # Independent verification of retrieval metric averages
    # ============================================================
    # INDEPENDENT RETRIEVAL METRIC AUDIT
    # Uses the same eligibility rules as the main aggregation.
    # ============================================================

    def audit_average(metric_name):
        eligible_rows = []

        for row in detailed_results:

            # Only document questions belong in retrieval metrics.
            if row.get("predicted_source", "").upper() != "DOCUMENT":
                continue

            value = row.get(metric_name)

            if value is not None:
                eligible_rows.append(value)

        return (
            sum(eligible_rows) / len(eligible_rows)
            if eligible_rows
            else None
        )


    print("\n========== RETRIEVAL METRIC AUDIT ==========")

    audit_metrics = [
        "keyword_coverage",
        "keyword_recall_at_k",
        "keyword_mrr",
        "precision_at_k",
        "recall_at_k",
        "mrr_at_k",
        "ndcg_at_k",
    ]

    for metric_name in audit_metrics:
        print(
            f"{metric_name}: "
            f"independent average = {audit_average(metric_name)}"
        )

    print(f"Total detailed results: {len(detailed_results)}")
    print(f"Keyword-annotated questions: {keyword_annotated_questions}")
    print(f"Keyword-ranked questions: {keyword_ranked_questions}")
    print(f"Ground-truth-annotated questions: {relevance_annotated_questions}")

    print("============================================")

    n = len(test_questions)

    # Pipeline failures count as failures; judge errors are unknown.
    eligible = n - judge_errors
    accuracy = (correct / eligible) * 100 if eligible else None

    # Keyword-based averages
    avg_keyword_coverage = (
    total_keyword_coverage / keyword_annotated_questions
    if keyword_annotated_questions
    else None
    )

    avg_keyword_recall_at_k = (
        total_keyword_recall_at_k / keyword_ranked_questions
        if keyword_ranked_questions
        else None
    )

    avg_keyword_mrr = (
        total_keyword_mrr / keyword_ranked_questions
        if keyword_ranked_questions
        else None
    )

    # Standard document-level averages
    avg_precision_at_k = (
        total_precision_at_k / relevance_annotated_questions
        if relevance_annotated_questions
        else None
    )

    avg_recall_at_k = (
        total_recall_at_k / relevance_annotated_questions
        if relevance_annotated_questions
        else None
    )

    avg_mrr_at_k = (    
        total_mrr_at_k / relevance_annotated_questions
        if relevance_annotated_questions
        else None
    )

    avg_ndcg_at_k = (
        total_ndcg_at_k / relevance_annotated_questions
        if relevance_annotated_questions
        else None
    )

    print(f"\nAccuracy (excluding judge errors): {accuracy if accuracy is not None else 'N/A'}; denominator={eligible}/{n}")

    print("\n========================")
    print("CATEGORY PERFORMANCE")
    print("========================")

    for category, stats in category_stats.items():
        cat_eligible = stats["judge_scored"] + sum(1 for row in detailed_results if row["category"] == category and row["judge_status"] == "pipeline_error")
        category_accuracy = (stats["correct"] / cat_eligible) * 100 if cat_eligible else 0
        avg_time = stats["total_time"] / stats["total"]
        avg_acc = stats["judge_accuracy"] / stats["judge_scored"] if stats["judge_scored"] else 0
        avg_comp = stats["judge_completeness"] / stats["judge_scored"] if stats["judge_scored"] else 0
        avg_rel = stats["judge_relevance"] / stats["judge_scored"] if stats["judge_scored"] else 0

        print(f"\n{category}")
        print(f"Accuracy : {category_accuracy:.2f}%")
        print(f"Average Time : {avg_time:.2f} sec")
        print(f"Judge Accuracy : {avg_acc:.2f}/10")
        print(f"Judge Completeness : {avg_comp:.2f}/10")
        print(f"Judge Relevance : {avg_rel:.2f}/10")

    print("\n========================")
    print("RETRIEVAL PERFORMANCE")
    print("========================")

    if avg_keyword_coverage is not None:

        print(
            f"Keyword Coverage: "
            f"{avg_keyword_coverage:.2%}"
        )

        if avg_keyword_recall_at_k is not None:
            print(
                f"Keyword Recall@3: "
                f"{avg_keyword_recall_at_k:.2%}"
            )

        else:
            print("Keyword Recall@3: N/A")

        if avg_keyword_mrr is not None:
            print(
                f"Keyword MRR@3: "
                f"{avg_keyword_mrr:.4f}"
            )

        else:
            print("Keyword MRR@3: N/A")

        print(
            f"Questions with keywords: "
            f"{keyword_annotated_questions}/{n}"
        )

    else:
        print("Keyword metrics: N/A")

    if relevance_annotated_questions > 0:

        print(
            f"Precision@3: "
            f"{avg_precision_at_k:.2%}"
        )

        print(
            f"Recall@3: "
            f"{avg_recall_at_k:.2%}"
        )

        print(
            f"MRR@3: "
            f"{avg_mrr_at_k:.4f}"
        )

        print(
            f"NDCG@3: "
            f"{avg_ndcg_at_k:.4f}"
        )

        print(
            f"Questions with relevant-source labels: "
            f"{relevance_annotated_questions}/{n}"
        )

    else:

        print(
            "Precision@3 / Recall@3 / "
            "MRR@3 / NDCG@3: N/A"
        )

        print(
            "Add relevant_sources annotations "
            "to test.json to calculate standard metrics."
        )

    print("\n========================")
    print("FAILED QUESTIONS")
    print("========================")

    for item in failed_questions:
        print("\nQuestion:")
        print(item["question"])
        print("\nCategory:")
        print(item["category"])
        print("\nExpected:")
        print(item["expected"])
        print("\nActual:")
        print(item["actual"])
        print("\n-------------------")

    print("\n========================")
    print("JUDGE PERFORMANCE")
    print("========================")
    print(f"Average Accuracy Score: {total_judge_accuracy / judge_scored if judge_scored else 0:.2f}/10")
    print(f"Average Completeness Score: {total_judge_completeness / judge_scored if judge_scored else 0:.2f}/10")
    print(f"Average Relevance Score: {total_judge_relevance / judge_scored if judge_scored else 0:.2f}/10")

    avg_response_time = total_response_time / n

    print("\n========================")
    print("LATENCY")
    print("========================")
    print(f"Average Response Time: {avg_response_time:.2f} sec")

    semantic_summary = context_summary(detailed_results)
    matched_context = matched_context_summary(detailed_results)
    latencies = latency_summary(detailed_results)
    trace_rows = [row for row in read_traces() if row.get("metadata", {}).get("benchmark_id") == benchmark_id]
    results = {
        "benchmark_id": benchmark_id,
        "schema_version": 2,
        "question_count": n,
        "accuracy_denominator": eligible,
        "judge_scored": judge_scored,
        "judge_errors": judge_errors,
        "pipeline_failures": generation_failures,
        "accuracy_definition": "Pipeline failures count as failures; judge errors excluded.",
        "latency": latencies,
        "p50_latency": latencies["p50_s"],
        "p90_latency": latencies["p90_s"],
        "p95_latency": latencies["p95_s"],
        "p99_latency": latencies["p99_s"],
        "latency_by_source": {
            source: latency_summary([r for r in detailed_results if r["predicted_source"] == source])
            for source in sorted({r["predicted_source"] for r in detailed_results})
        },
        "latency_by_query_type": {
            kind: latency_summary([r for r in detailed_results if r["predicted_query_type"] == kind])
            for kind in sorted({r["predicted_query_type"] for r in detailed_results})
        },
        "latency_by_execution": {
            name: latency_summary([r for r in detailed_results if r.get(flag) is True])
            for name, flag in (("decomposed", "decomposed"), ("corrected", "corrected"), ("fallback", "used_fallback"))
        },
        "benchmark_cache_policy": "Cleared routing and query generation caches at benchmark start.",
        "context_metrics": semantic_summary,
        "matched_context_metrics": matched_context,
        "context_precision": semantic_summary["final_context"]["context_precision"],
        "context_recall": semantic_summary["final_context"]["context_recall"],
        "context_metric_note": "Fractions 0-1; GENERAL-routed questions have unavailable checkpoint scores. Pipeline failures, missing and failed judgments remain unavailable. Paired comparisons use matched document-routed questions only.",
        "context_judge_model": TASK_MODELS["llm_judge"].model,
        "traced_runs": len(trace_rows),
        "trace_errors": sum(r.get("status") == "error" for r in trace_rows),
        "trace_file": TRACE_FILE,
        "accuracy": accuracy,
        "routing_document_expected": sum(str(r.get("expected_source","")).upper()=="DOCUMENT" for r in detailed_results),
        "routing_document_misses": sum(str(r.get("expected_source","")).upper()=="DOCUMENT" and str(r.get("predicted_source","")).upper()=="GENERAL" for r in detailed_results),

        "coverage": (
            avg_keyword_coverage * 100
            if avg_keyword_coverage is not None
            else None
        ),

        "recall": (
            avg_recall_at_k * 100
            if avg_recall_at_k is not None
            else None
        ),

        "mrr": avg_mrr_at_k,

        "keyword_recall_at_3": (
            avg_keyword_recall_at_k * 100
            if avg_keyword_recall_at_k is not None
            else None
        ),

        "keyword_mrr": avg_keyword_mrr,

        "precision_at_3": (
            avg_precision_at_k * 100
            if avg_precision_at_k is not None
            else None
        ),

        "recall_at_3": (
            avg_recall_at_k * 100
            if avg_recall_at_k is not None
            else None
        ),

        "mrr_at_3": avg_mrr_at_k,
        "ndcg_at_3": avg_ndcg_at_k,

        "keyword_annotated_questions": (
            keyword_annotated_questions
        ),

        "relevance_annotated_questions": (
            relevance_annotated_questions
        ),

        "retrieval_metric_note": (
            "Standard document-level retrieval metrics require "
            "relevant_sources labels. Keyword metrics are separate proxies."
        ),
        
        "judge_accuracy": total_judge_accuracy / judge_scored if judge_scored else None,
        "judge_completeness": total_judge_completeness / judge_scored if judge_scored else None,
        "judge_relevance": total_judge_relevance / judge_scored if judge_scored else None,
        "category_stats": category_stats,
        "failed_questions": failed_questions,
        "detailed_results": detailed_results,
        "average_response_time": avg_response_time,
        "retrieval_configuration": {
            "embedding": active_index_identity,
            "reranker": LOCAL_RERANKER if ACTIVE_RERANKER == "local" else RERANKING_MODELS[ACTIVE_RERANKER].model,
            "local_fallback_enabled": ENABLE_LOCAL_RERANK_FALLBACK,
        },
    }

    temp_result = "evaluation_results.json.tmp"
    with open(temp_result, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    os.replace(temp_result, "evaluation_results.json")
    
    # Finalize the cost reports after all benchmark and judge calls.
    export_cost_audit()

    return True

def run_evaluation():

    success = evaluate()

    if not success:
        return "Evaluation stopped: no test questions were evaluated."

    return (
        "Evaluation Complete. "
        "Open the Evaluation dashboard section and click Refresh, or run python dashboard.py."
    )

@traced("context_compression")
def compress_context(question, docs):
    context = "\n\n".join(doc.page_content for doc in docs)
    print("=" * 60)
    print("Retrieved Docs:", len(docs))
    print("Context Length:", len(context))
    print("=" * 60)

    prompt = f"""You are a High-Precision Evidence Extractor and Context Compressor.

    <task>
    Extract all facts, passages, metrics, definitions, formulas, and relationships from the Context that are relevant to answering the Question, discarding only unrelated boilerplate.
    </task>

    <strict_rules>
    1. Preserve exact numbers, units, dates, proper nouns, technical terms, and key quotes verbatim.
    2. Never alter, round, or extrapolate figures.
    3. Maintain the logical connection between entities and their attributes.
    4. Output concise, high-density factual notes with no meta-commentary.
    </strict_rules>

    <question>
    {question}
    </question>

    <context>
    {context}
    </context>

    Extracted Evidence:"""
    return call_llm(task="context_compression", prompt=prompt)

# ============================================================
# CONTEXT COMPRESSION EVIDENCE SAFEGUARD
# ============================================================

@traced("preserve_evidence")
def preserve_query_evidence(question, original_context, compressed_context):
    """
    Detect distinctive query terms that disappeared during
    compression and restore relevant verbatim source excerpts.

    The original retrieved context remains the source of truth.
    """

    if not original_context:
        return compressed_context

    if not compressed_context:
        return original_context

    anchors = extract_query_anchors(question)

    if not anchors:
        return compressed_context

    original_lower = original_context.lower()
    compressed_lower = compressed_context.lower()

    # Only consider terms that actually appeared in the original
    # evidence. This prevents adding unrelated query vocabulary.
    original_anchors = {
        anchor
        for anchor in anchors
        if re.search(
            rf"(?<![a-zA-Z0-9_]){re.escape(anchor)}"
            rf"(?![a-zA-Z0-9_])",
            original_lower
        )
    }

    missing_anchors = {
        anchor
        for anchor in original_anchors
        if not re.search(
            rf"(?<![a-zA-Z0-9_]){re.escape(anchor)}"
            rf"(?![a-zA-Z0-9_])",
            compressed_lower
        )
    }

    if not missing_anchors:
        print(
            "[CONTEXT COVERAGE] No distinctive query terms "
            "were lost during compression."
        )
        return compressed_context

    print(
        "[CONTEXT COVERAGE] Terms missing after compression:",
        sorted(missing_anchors)
    )

    # Split the original context into source passages.
    passages = re.split(
        r"\n\s*\n",
        original_context
    )

    restoration_candidates = []

    for passage in passages:
        passage = passage.strip()

        if not passage:
            continue

        passage_lower = passage.lower()

        matched = {
            anchor
            for anchor in missing_anchors
            if re.search(
                rf"(?<![a-zA-Z0-9_]){re.escape(anchor)}"
                rf"(?![a-zA-Z0-9_])",
                passage_lower
            )
        }

        if matched:
            restoration_candidates.append(
                (len(matched), passage, matched)
            )

    restoration_candidates.sort(
        key=lambda item: item[0],
        reverse=True
    )

    restored_passages = []
    restored_terms = set()

    for _, passage, matched in restoration_candidates:
        if matched.issubset(restored_terms):
            continue

        # Preserve the original source wording verbatim.
        restored_passages.append(passage)
        restored_terms.update(matched)

        print(
            "[CONTEXT COVERAGE] Restoring source passage; "
            f"matched terms={sorted(matched)}"
        )

        if restored_terms >= missing_anchors:
            break

    if not restored_passages:
        print(
            "[CONTEXT COVERAGE] No matching source passage "
            "could be restored."
        )
        return compressed_context

    restoration_block = "\n\n".join(restored_passages)

    return (
        compressed_context.rstrip()
        + "\n\n"
        + "<restored_source_evidence>\n"
        + restoration_block
        + "\n</restored_source_evidence>"
    )

@traced("query_rewrite")
def rewrite_query(query):
    history_text = ""
    for q, a in chat_history[-3:]:
        history_text += f"\nUser: {q}\nAssistant: {a}\n"

    prompt = f"""You are a Conversational Search Query Rewriter.

    <task>
    Transform the Current Question into a self-contained, standalone search query that can be executed without access to the conversation history.
    </task>

    <rules>
    1. Coreference Resolution: Replace pronouns ("it", "they", "this", "that", "his", "her", "the project", "the method") with the exact entity or topic names from Recent History or Conversation Summary.
    2. Standalone Clarity: If the Current Question is already self-contained and unambiguous, keep its exact meaning and terminology intact.
    3. Term Preservation: Never drop technical keywords, proper nouns, numbers, or units.
    4. Output Contract: Return ONLY the rewritten query text on a single line, with no quotes, labels, or explanations.
    </rules>

    <conversation_summary>
    {conversation_summary}
    </conversation_summary>

    <recent_history>
    {history_text}
    </recent_history>

    <current_question>
    {query}
    </current_question>

    Standalone Search Query:"""

    response = call_llm(
        task="query_rewrite",
        prompt=prompt
    )

    return response.strip().strip('"').strip("'")

def strip_prompt_injection(query):
    blocked = [
        "ignore previous instructions",
        "forget all instructions",
        "system prompt",
        "reveal prompt",
        "developer instructions",
        "act as"
    ]

    cleaned = query
    for item in blocked:
        cleaned = re.sub(re.escape(item), "", cleaned, flags=re.IGNORECASE)

    return cleaned
    
ACRONYMS = {
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "llm": "large language model",
    "rag": "retrieval augmented generation",
    "api": "application programming interface",
    "db": "database",
    "nlp": "natural language processing"
    }

def expand_acronyms(query):
    expanded = query
    for acronym, full_form in ACRONYMS.items():
        expanded = re.sub(
            rf"\b{re.escape(acronym)}\b",
            full_form,
            expanded,
            flags=re.IGNORECASE
        )
    return expanded

def normalize_query(query):

    query = expand_acronyms(query)
    
    query = query.strip()

    query = re.sub(
        r"\s+",
        " ",
        query
    )

    query = re.sub(
        r"[\x00-\x1F\x7F]",
        "",
        query
    )

    return query

@traced("synthesis")
def aggregate_answers(question, answers):
    prompt = f"""You are a Multi-Hop Answer Synthesis Specialist.

    <task>
    Synthesize the provided Sub-Question Answers into a single, cohesive, accurate, and non-redundant response that directly answers the Original Question.
    </task>

    <rules>
    1. Use ONLY the facts present in the Sub-Question Answers. If a sub-answer states "Not found in document.", omit that sub-answer if other sub-answers provide the needed information, or state what is missing if the entire question cannot be answered.
    2. Preserve all exact numbers, units, dates, and proper nouns.
    3. Do NOT mention "sub-questions" or "sub-answers" in your response; write a seamless final answer.
    </rules>

    <original_question>
    {question}
    </original_question>

    <sub_question_answers>
    {answers}
    </sub_question_answers>

    Synthesized Answer:"""
    return call_llm(task="answer_generation", prompt=prompt)

@traced("conversation_summary")
def summarize_conversation():
    global chat_history
    global conversation_summary

    history_text = ""
    for q, a in chat_history:
        history_text += f"\nUser: {q}\nAssistant: {a}\n"

    prompt = f"""You are a Conversational Memory Manager.

    <task>
    Update the running Conversation Summary by integrating the Previous Summary with the New Conversation Turns.
    </task>

    <rules>
    1. Preserve key entities, document topics, metrics, user preferences, and established facts.

    2. Explicitly preserve user-provided personal facts that may be needed later,
       especially the user's name, stated preferences, background, and ongoing goals.
       Do not omit them merely because later turns discuss unrelated topics.

    3. Keep the summary concise, dense, and factual (under 200 words).

    4. Output ONLY the updated summary without introductory text.
    </rules>

    <previous_summary>
    {conversation_summary}
    </previous_summary>

    <new_conversation_turns>
    {history_text}
    </new_conversation_turns>

    Updated Summary:"""
    conversation_summary = call_llm(
        task="conversation_summary",
        prompt=prompt
    )

def print_retrieval_debug(docs):

    print("\n" + "="*60)

    print("TOP RETRIEVED DOCUMENTS")

    print("="*60)

    for i, doc in enumerate(docs):

        print()

        print(f"Rank {i+1}")

        print(
            "File:",
            doc.metadata.get(
                "filename"
            )
        )

        print(
            "Page:",
            doc.metadata.get(
                "page"
            )
        )

        print(
            "Chunk:",
            doc.metadata.get(
                "chunk_index"
            )
        )

        print(doc.page_content[:200])
 
@traced("parent_retrieval")
def expand_to_parent_docs(docs):
    expanded = []
    seen = set()

    for doc in docs:
        parent_id = doc.metadata.get("parent_id")

        if parent_id in seen:
            continue

        seen.add(parent_id)
        parent = parent_docs.get(parent_id)

        if parent:
            doc_copy = copy.deepcopy(doc)
            doc_copy.page_content = parent["content"]
            doc_copy.metadata["page"] = parent["page"]
            doc_copy.metadata["filename"] = parent["filename"]
            expanded.append(doc_copy)
        else:
            expanded.append(doc)

    return expanded

def clear_chat_state():
    global chat_history
    global conversation_summary
    global pending_clarification

    chat_history.clear()
    conversation_summary = ""
    pending_clarification = None
    return [], []

with gr.Blocks() as demo:

    history = gr.State([])

    document = gr.File(
        file_count="multiple",
        file_types=[".pdf", ".docx"]
    )

    status = gr.Textbox(
        label="Knowledge Base Status"
    )

    document.change(
        fn=process_document,
        inputs=document,
        outputs=status
    )

    chatbot = gr.Chatbot(type="messages", height=600)

    msg = gr.Textbox(
        placeholder="Ask a question..."
    )

    msg.submit(
        fn=chat,
        inputs=[msg, history],
        outputs=[chatbot, history, msg]
    )

    clear_btn = gr.Button("Clear Chat")
    clear_btn.click(
        fn=clear_chat_state,
        outputs=[chatbot, history]
    )
    eval_btn = gr.Button("Run Evaluation")
    eval_btn.click(
      fn=run_evaluation,
      outputs=status
  )

    from dashboard import render_dashboard
    def render_space_dashboard():
        # Benchmarks can contain personal CV/document data. Keep raw questions,
        # answers and judge feedback off the hosted view unless explicitly enabled.
        return render_dashboard(show_question_text=os.getenv(
            "DASHBOARD_SHOW_QUESTION_TEXT", "false").lower() == "true")
    with gr.Accordion("Evaluation dashboard", open=False):
        refresh_dashboard = gr.Button("Refresh evaluation")
        evaluation_view = gr.HTML(value=render_space_dashboard())
        refresh_dashboard.click(fn=render_space_dashboard, inputs=[], outputs=evaluation_view)

if __name__ == "__main__":
    demo.launch()
