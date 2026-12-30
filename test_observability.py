"""Offline integration tests: python -m unittest -v test_observability.py."""
import ast
import contextlib
import io
import json
import os
import tempfile
import unittest
import uuid
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import rag_observability as obs
import dashboard

SOURCE=Path(__file__).with_name("main.py")

def extract(*names, namespace=None):
    ns=dict(vars(obs)); ns.update(namespace or {})
    tree=ast.parse(SOURCE.read_text())
    nodes=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SOURCE),"exec"),ns)
    return ns

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.old_trace=obs.TRACE_FILE
        self.old_enabled=obs.TRACE_ENABLED
        obs.TRACE_FILE=str(Path(self.tmp.name)/"rag_traces.jsonl")
        obs.TRACE_ENABLED=True
        self.item={"id":"Q01","question":"What is the OS?","reference_answer":"Manages resources.",
                   "reference_claims":["manages CPU","manages memory"],"expected_source":"DOCUMENT","category":"fact"}
    def tearDown(self):
        obs.TRACE_FILE=self.old_trace; obs.TRACE_ENABLED=self.old_enabled; self.tmp.cleanup()
    def test_context_precision(self):
        self.assertAlmostEqual(obs.rank_aware_precision([True,True,False,True,False]),.9166666667)
        self.assertEqual(obs.rank_aware_precision([False,False]),0)
    def test_context_recall_and_reuse(self):
        j=Mock(return_value='{"relevance":[true,false,true],"supported":[true,false]}')
        scores=obs.evaluate_context(self.item,{k:["a","b","c"] for k in obs.STAGES},j)
        self.assertEqual(j.call_count,1)
        self.assertEqual(scores["stages"]["final_context"]["context_recall"],.5)
        self.assertAlmostEqual(scores["stages"]["final_context"]["context_precision"],(1+2/3)/2)
        self.assertTrue(scores["stages"]["final_context"]["reused_judgment"])
    def test_general_not_applicable(self):
        j=Mock()
        r=obs.evaluate_context(dict(self.item,expected_source="GENERAL"),{},j)
        self.assertEqual(r["status"],"not_applicable"); j.assert_not_called()
    def test_empty_vs_missing_vs_failed(self):
        r=obs.evaluate_context(self.item,{"hybrid_rrf":[],"final_context":["a"]},Mock(return_value='{"relevance":[1],"supported":[true,false]}'))
        self.assertEqual(r["stages"]["hybrid_rrf"]["context_recall"],0)
        self.assertIsNone(r["stages"]["reranked"]["context_recall"])
        self.assertIsNone(r["stages"]["final_context"]["context_precision"])
    def test_claim_extraction_optional(self):
        x=dict(self.item); x.pop("reference_claims")
        j=Mock(side_effect=['{"claims":["one"]}','{"relevance":[true],"supported":[true]}'])
        r=obs.evaluate_context(x,{"final_context":["a"]},j)
        self.assertEqual(r["stages"]["final_context"]["context_recall"],1)
    def test_context_size_guard(self):
        old=obs.CONTEXT_CHAR_LIMIT; obs.CONTEXT_CHAR_LIMIT=10
        try:
            j=Mock(); r=obs.evaluate_context(self.item,{"final_context":["a"*20]},j)
            self.assertEqual(r["stages"]["final_context"]["status"],"too_large"); j.assert_not_called()
        finally: obs.CONTEXT_CHAR_LIMIT=old
    def test_summary_excludes_missing(self):
        r={"expected_source":"DOCUMENT","context_evaluation":{"stages":{"final_context":{"context_precision":0.0,"context_recall":.5}}}}
        summary=obs.context_summary([r,{"expected_source":"DOCUMENT"}])["final_context"]
        self.assertEqual(summary["eligible_questions"],2)
        self.assertEqual(summary["context_precision_evaluated"],1)
        self.assertEqual(summary["context_precision"],0)
    def test_latency(self):
        d=obs.latency_summary([{"response_time":v} for v in [1,2,3,4,5]])
        self.assertEqual(d["p50_s"],3); self.assertAlmostEqual(d["p95_s"],4.8)
        self.assertIsNone(obs.latency_summary([])["p99_s"])
    def test_nested_trace_cost_and_privacy(self):
        with obs.trace_session("benchmark",question_id="Q01") as r:
            with obs.trace_span("parent") as p:
                with obs.trace_span("child") as c:
                    entry={"Cost (USD)":.01,"Estimated Cost (USD)":None,"Actual Model":"fake"}
                    obs.trace_usage(entry)
                    self.assertEqual(entry["Span ID"],c["span_id"])
                    self.assertEqual(c["parent_span_id"],p["span_id"])
                obs.trace_event("unused", reason="not needed")
            self.assertEqual(obs.trace_id(),r["trace_id"])
        rows=obs.read_traces()
        self.assertEqual(len(rows),1); self.assertEqual(rows[0]["known_api_cost_usd"],.01)
        self.assertEqual(len(rows[0]["spans"]),3)
        self.assertNotIn("_origin",rows[0])
    def test_error_trace(self):
        with self.assertRaises(RuntimeError):
            with obs.trace_session("query"):
                with obs.trace_span("bad"):
                    raise RuntimeError("private error")
        r=obs.read_traces()[0]
        self.assertEqual(r["status"],"error"); self.assertEqual(r["spans"][0]["status"],"error")
        self.assertNotIn("private error",json.dumps(r))
    def test_cache_wrapper(self):
        from functools import lru_cache
        @obs.traced("test")
        @lru_cache(maxsize=2)
        def cached(x): return x
        self.assertEqual(cached(1),1); cached.cache_clear()
        self.assertEqual(cached.cache_info().currsize,0)
    def test_round_robin(self):
        self.assertEqual(obs.merge_context_units([{"final_context":["a","b"]},{"final_context":["c","a"]}],"final_context"),["a","c","b"])
    def pipeline(self, *, decompose=False, general=False, compression=False):
        docs=[SimpleNamespace(page_content="A"*7000 if compression else "CPU evidence", metadata={"filename":"x","page":0}),
              SimpleNamespace(page_content="Memory evidence",metadata={"filename":"x","page":1})]
        retriever=SimpleNamespace(search_kwargs={},invoke=lambda q:docs)
        def route(q, include_decomposition=True):
            return {"question_source":"GENERAL" if general else "DOCUMENT","query_type":"concept","intent":"explanation",
                    "requires_decomposition":bool(decompose and include_decomposition),"should_rewrite":False}
        ns=dict(time=time,re=__import__("re"),traceback=__import__("traceback"),
                retriever=retriever,chat_history=[],conversation_summary="",all_chunks=docs,pending_clarification=None,
                ENABLE_HUMAN_CLARIFICATION=False,ENABLE_GENERAL_ROUTING=True, ENABLE_SUBQUESTION_DECOMPOSITION=True,
                ENABLE_QUERY_REWRITE=True, ENABLE_MULTI_QUERY=True,ENABLE_RERANKING=True,ENABLE_PARENT_RETRIEVAL=True,
                ENABLE_CONTEXT_COMPRESSION=True,strip_prompt_injection=lambda q:q, normalize_query=lambda q:q,
                classify_question=route,question_needs_rewrite_fallback=lambda *a:False,
                decompose_question=lambda q:["a","b"],aggregate_answers=lambda *a:"synthesized",
                merge_subquestion_rankings=lambda x:[d for l in x for d in l],
                bm25_search=lambda *a,**kw:docs,reciprocal_rank_fusion=lambda *a:docs,
                rerank_documents=lambda q,ds,top_k:ds[::-1],print_retrieval_debug=lambda *a:None,
                compress_context=lambda *a:"Compressed CPU\n\nCompressed memory",
                preserve_query_evidence=lambda q,o,c:c,generate_answer=lambda p:"answer",
                normalize_answer=lambda a:a,answer_general_question=lambda q:"general",
                run_answer_quality_pipeline=lambda q,c,a,**kw:(a,{"confidence":10},{},{}),
                summarize_conversation=lambda:None)
        return extract("answer_question",namespace=ns)
    def test_actual_pipeline_normal_checkpoints(self):
        ns=self.pipeline(compression=True)
        r=ns["answer_question"]("What is OS?")
        self.assertEqual(r["context_checkpoints"]["hybrid_rrf"][1],"Memory evidence")
        self.assertEqual(r["context_checkpoints"]["reranked"][0],"Memory evidence")
        self.assertEqual(r["context_checkpoints"]["final_context"],["Compressed CPU","Compressed memory"])
        self.assertEqual(obs.read_traces()[0]["trace_id"],r["trace_id"])
    def test_actual_pipeline_decomposed_trace(self):
        ns=self.pipeline(decompose=True)
        r=ns["answer_question"]("complex")
        self.assertEqual(r["answer"],"synthesized")
        self.assertEqual(set(r["context_checkpoints"]),set(obs.STAGES))
        runs=obs.read_traces(); self.assertEqual(len(runs),1)
        sub=[s for s in runs[0]["spans"] if s["name"]=="answer_question"]
        self.assertEqual(len(sub),3)
        self.assertTrue(all(s["parent_span_id"]==sub[0]["span_id"] for s in sub[1:]))
    def test_actual_pipeline_general(self):
        r=self.pipeline(general=True)["answer_question"]("hi")
        self.assertTrue(all(v==[] for v in r["context_checkpoints"].values()))
    def test_actual_evaluate_integration(self):
        ns=self.pipeline()
        for name in ["classify_question","classify_question_qwen_fallback","generate_search_queries"]:
            ns.setdefault(name,Mock()); ns[name].cache_clear=Mock()
        def judge(prompt):
            payload=json.loads(prompt.split("\n",1)[1])
            return {"relevance":[True]*len(payload["ordered_context_units"]),
                    "supported":[True]*len(payload["reference_claims"])}
        ns.update(uuid=uuid,os=os,json=json,TRACE_FILE=obs.TRACE_FILE,
                  cost_audit_log=[], last_index_cost_entries=[],export_cost_audit=lambda:None,
                  load_test_set=lambda p:[self.item],ENABLE_CONTEXT_EVALUATION=True,
                  context_judge=judge,judge_answer=lambda *a:{"accuracy":10,"completeness":10,"relevance":10,"feedback":"ok"},
                  evaluate_retrieval=lambda *a,**kw:{"keyword_annotated":True,"keyword_rank_metrics_available":True,
                     "ground_truth_available":True,"keyword_coverage":1,"keyword_recall_at_k":1,"keyword_mrr":1,
                     "precision_at_k":1,"recall_at_k":1,"mrr_at_k":1,"ndcg_at_k":1},
                  TASK_MODELS={"llm_judge":SimpleNamespace(model="mock")},active_index_identity={},ACTIVE_RERANKER="local",
                  LOCAL_RERANKER="mock",ENABLE_LOCAL_RERANK_FALLBACK=True)
        env=extract("evaluate",namespace=ns)
        cwd=os.getcwd()
        try:
            os.chdir(self.tmp.name)
            self.assertTrue(env["evaluate"]())
            data=json.loads(Path("evaluation_results.json").read_text(encoding="utf-8"))
            self.assertEqual(data["traced_runs"],1)
            self.assertEqual(data["context_precision"],1); self.assertEqual(data["context_recall"],1)
            self.assertEqual(data["detailed_results"][0]["trace_id"],obs.read_traces()[0]["trace_id"])
            self.assertEqual(data["latency"]["count"],1)
            self.assertIn("Trace explorer",dashboard.render_dashboard(traces_path=obs.TRACE_FILE))
        finally: os.chdir(cwd)
    def test_dashboard_legacy_and_privacy(self):
        source=Path(__file__).with_name("evaluation_results.json")
        body=dashboard.render_dashboard(str(source),obs.TRACE_FILE)
        self.assertIn("47.29 s",body); self.assertIn("Historical evaluation",body)
        private=dashboard.render_dashboard(str(source),obs.TRACE_FILE,False)
        self.assertNotIn("According to the uploaded OPERATING SYSTEM.pdf notes",private)
    def test_dashboard_escape(self):
        trace={"trace_id":"abc","spans":[{"name":"<script>alert(1)</script>","span_id":"1","status":"ok","duration_s":.1}],"duration_s":1}
        self.assertIn("&lt;script&gt;",dashboard.span_table(trace))
        self.assertNotIn("<script>",dashboard.span_table(trace))

if __name__=="__main__":
    unittest.main(verbosity=2)
