"""Adv-RAG evaluation dashboard. No additional packages required.
Run: python dashboard.py --port 7861 (or refresh in the Gradio app).
"""
import argparse
import html
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from rag_observability import STAGES, latency_summary, read_traces

CSS = """
<style>
.advdash{font-family:system-ui,sans-serif;color:#172b40;background:#f6f8fb;border-radius:16px;padding:22px;line-height:1.5}
.advdash *{box-sizing:border-box}.advdash h1{font-size:25px;margin:0 0 5px}.advdash h2{font-size:18px;margin:25px 0 10px}
.advdash h3{font-size:14px;margin:8px 0}.advdash .muted{color:#52677c;font-size:13px}
.advdash .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.advdash .metric{background:white;border:1px solid #dce4ec;border-radius:12px;padding:14px;min-width:0}
.advdash .value{font-size:25px;font-weight:700;letter-spacing:-.6px;margin:6px 0;color:#123e65}
.advdash .scroll{overflow-x:auto;background:white;border:1px solid #dce4ec;border-radius:12px}
.advdash table{width:100%;border-collapse:collapse;font-size:13px;text-align:left}.advdash th,.advdash td{padding:10px;border-bottom:1px solid #e7edf3;vertical-align:top}
.advdash th{background:#e9f0f7;color:#253e54;white-space:nowrap}.advdash details{background:white;border:1px solid #dce4ec;border-radius:10px;padding:12px;margin:7px 0}
.advdash summary{cursor:pointer;font-weight:600}.advdash .bar{background:#e7edf3;border-radius:6px;height:12px;overflow:hidden;position:relative;min-width:90px}
.advdash .fill{position:absolute;top:0;bottom:0;background:#2d7aa1;border-radius:5px}.advdash .err{color:#a33333}.advdash .good{color:#14735c}
.advdash code{overflow-wrap:anywhere;color:#264966}.advdash pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px;color:#263f54}
.advdash .pill{font-size:12px;border-radius:8px;background:#e9f0f7;padding:3px 7px}
.advdash .notice{background:#fff8e7;border:1px solid #efe0b5;padding:10px;border-radius:8px;font-size:13px}
</style>
"""


def esc(v):
    return html.escape(str(v if v is not None else "—"), quote=True)


def num(v, suffix="", scale=1, digits=2):
    if not isinstance(v,(float,int)) or not math.isfinite(v):
        return "—"
    return f"{v*scale:,.{digits}f}{suffix}"


def card(label,value,note=""):
    return f'<div class="metric"><div class="muted">{esc(label)}</div><div class="value">{esc(value)}</div><div class="muted">{esc(note)}</div></div>'


def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{esc(h)}</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{esc(v)}</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def load_results(path):
    try:
        data=json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data,dict) else {}
    except (OSError,ValueError):
        return {}


def span_table(trace):
    spans=trace.get("spans",[])
    duration=max(float(trace.get("duration_s",0) or 0), .001)
    spans=sorted(spans,key=lambda x: x.get("offset_s",0) or 0)
    depths={}
    output=[]
    for span in spans:
        parent=span.get("parent_span_id")
        depth=min(depths.get(parent,-1)+1,6)
        depths[span.get("span_id")]=depth
        start=float(span.get("offset_s",0) or 0)
        width=float(span.get("duration_s",0) or 0)
        left=max(0,min(100,start/duration*100))
        portion=max(0,min(100-left,width/duration*100))
        name=("↳ "*depth)+str(span.get("name",""))
        status=span.get("status","")
        meta=span.get("metadata",{})
        output.append(f'<tr><td>{esc(name)}</td><td>{esc(status)}</td><td>{num(width," s",digits=3)}</td>'
                      f'<td style="min-width:150px"><div class="bar"><div class="fill" style="left:{left:.3f}%;width:{portion:.3f}%"></div></div></td>'
                      f'<td>{esc(json.dumps(meta,ensure_ascii=False))}</td></tr>')
    return '<div class="scroll"><table><thead><tr><th>Stage</th><th>Status</th><th>Duration</th><th>Timeline</th><th>Metadata</th></tr></thead><tbody>'+''.join(output)+'</tbody></table></div>'


def trace_details(trace):
    meta=trace.get("metadata",{})
    calls=trace.get("api_calls",[])
    title=f'{meta.get("question_id",trace.get("kind","query"))} · {trace.get("status","")} · {num(trace.get("duration_s")," s")} · {trace.get("trace_id","")[:12]}'
    call_rows=[[c.get(k) for k in ("Task","Actual Model","Attempt","Total Tokens","Cost (USD)","Estimated Cost (USD)")] for c in calls]
    return ('<details><summary>'+esc(title)+'</summary><p class="muted">Trace ID: '+esc(trace.get("trace_id"))+
            ' | '+esc(trace.get("started_at"))+' | Answer latency: '+esc(num(meta.get("answer_latency_s")," s"))+
            ' | Recorded cost: $'+esc(num(trace.get("known_api_cost_usd"),digits=6))+
            ' | Estimated additional: $'+esc(num(trace.get("estimated_additional_cost_usd"),digits=6))+'</p>'+
            span_table(trace)+'<h3>API usage</h3>'+
            table(["Task","Actual model","Attempt","Tokens","Reported $","Estimated $"],call_rows)+
            '</details>')


def render_dashboard(results_path="evaluation_results.json", traces_path=None, show_question_text=True):
    data=load_results(results_path)
    all_traces=read_traces(traces_path)
    details=data.get("detailed_results",[])
    lat=data.get("latency") or latency_summary(details)
    metrics=data.get("context_metrics",{})
    run_id=data.get("benchmark_id")
    traces=[r for r in all_traces if run_id and r.get("metadata",{}).get("benchmark_id")==run_id]
    query_traces=[r for r in all_traces if r.get("kind")=="query"]
    out=[CSS,'<section class="advdash"><h1>Adv-RAG evaluation</h1>',
         f'<div class="muted">{esc(data.get("question_count",len(details)))} benchmark questions · {esc(run_id or "Historical evaluation")}</div>']
    if not data:
        out.append('<p class="notice">No evaluation results found. Upload the documents and run the benchmark first.</p>')
    elif not metrics:
        out.append('<p class="notice">Historical evaluation loaded. Latency percentiles are calculated from recorded response times; semantic context metrics and traces require a new run.</p>')
    if data.get("historical_only"):
        out.append('<p class="notice">Historical result: context scores and traces were not captured. Run the new evaluator to populate them.</p>')
    out.append('<h2>Answer quality</h2><div class="grid">'+
               card("Accuracy",num(data.get("accuracy"),"%"))+
               card("Keyword coverage",num(data.get("coverage"),"%"))+
               card("Judge accuracy",num(data.get("judge_accuracy"),"/10"))+
               card("Completeness",num(data.get("judge_completeness"),"/10"))+
               card("Relevance",num(data.get("judge_relevance"),"/10"))+'</div>')
    final=metrics.get("final_context",{})
    out.append('<h2>Retrieval quality</h2><div class="grid">'+
               card("Context precision",num(final.get("context_precision"),"%",100),f'{final.get("context_precision_evaluated",0)} scored')+
               card("Context recall",num(final.get("context_recall"),"%",100),f'{final.get("context_recall_evaluated",0)} scored')+
               card("Precision@3",num(data.get("precision_at_3"),"%"))+
               card("Recall@3",num(data.get("recall_at_3"),"%"))+
               card("MRR@3",num(data.get("mrr_at_3"),digits=4))+
               card("NDCG@3",num(data.get("ndcg_at_3"),digits=4))+'</div>')
    labels={"hybrid_rrf":"Hybrid retrieval + RRF","reranked":"After reranking","final_context":"Final context"}
    out.append('<h3>Semantic context checkpoints</h3>'+table(
        ["Checkpoint","Context precision","Context recall","Precision scored","Recall scored","Eligible"],
        [[labels[k],num(metrics.get(k,{}).get("context_precision"),"%",100),
          num(metrics.get(k,{}).get("context_recall"),"%",100),
          metrics.get(k,{}).get("context_precision_evaluated",0),
          metrics.get(k,{}).get("context_recall_evaluated",0),
          metrics.get(k,{}).get("eligible_questions")] for k in STAGES]))
    out.append('<p class="muted">Final context precision uses ordered compressed paragraphs where compression occurred; decomposed queries use child evidence, not generated subanswers. Scores are judge-based; missing values are not zero.</p>')
    out.append('<h2>Latency &amp; observability</h2><div class="grid">'+
               ''.join(card(label,num(lat.get(key)," s")) for label,key in
                       [("Average","average_s"),("P50","p50_s"),("P90","p90_s"),("P95","p95_s"),("P99","p99_s")])+
               card("Traced benchmark runs",str(data.get("traced_runs")) if data.get("traced_runs") is not None else "—",f'{len(traces)} matching local traces')+
               card("Recorded API cost",num(sum(t.get("known_api_cost_usd",0) for t in traces),digits=6) if traces else "—","USD; excludes indexing")+
               card("Estimated additional cost",num(sum(t.get("estimated_additional_cost_usd",0) for t in traces),digits=6) if traces else "—","USD; not billed cost")+'</div>')
    if data.get("latency_by_source"):
        out.append('<h3>Latency by routing source</h3>'+table(["Source","Count","P50","P95","Average"],[
            [key,v.get("count"),num(v.get("p50_s")," s"),num(v.get("p95_s")," s"),num(v.get("average_s")," s")]
            for key,v in data["latency_by_source"].items()]))
    if data.get("latency_by_query_type"):
        out.append('<h3>Latency by query type</h3>'+table(["Type","Count","P50","P95","Average"],[
            [key,v.get("count"),num(v.get("p50_s")," s"),num(v.get("p95_s")," s"),num(v.get("average_s")," s")]
            for key,v in data["latency_by_query_type"].items()]))
    if data.get("latency_by_execution"):
        out.append('<h3>Latency by executed workflow (overlapping groups)</h3>'+table(["Workflow","Count","P50","P95","Average"],[
            [key,v.get("count"),num(v.get("p50_s")," s"),num(v.get("p95_s")," s"),num(v.get("average_s")," s")]
            for key,v in data["latency_by_execution"].items()]))
    cat=data.get("category_stats",{})
    if cat:
        out.append('<h2>Category performance</h2>'+table(["Category","Questions","Accuracy","Average latency"],[
            [key,v.get("total"),num(v["correct"]/v["total"],"%",100) if v.get("total") else "—",
             num(v["total_time"]/v["total"]," s") if v.get("total") else "—"] for key,v in cat.items()]))
    out.append('<h2>Benchmark question breakdown</h2>')
    if details:
        for i,row in enumerate(details,1):
            final_row=row.get("context_evaluation",{}).get("stages",{}).get("final_context",{})
            label=f'{row.get("question_id",i)} · {num(row.get("response_time")," s")}'
            if show_question_text:
                label += " · " + str(row.get("question",""))
            if not show_question_text:
                out.append('<details><summary>'+esc(label)+'</summary><p class="muted">Trace: '+esc(row.get("trace_id"))+
                           ' | Context precision: '+esc(num(final_row.get("context_precision"),"%",100))+
                           ' | Context recall: '+esc(num(final_row.get("context_recall"),"%",100))+'</p></details>')
                continue
            out.append('<details><summary>'+esc(label)+'</summary>'+
                       '<p class="muted">Trace: '+esc(row.get("trace_id"))+' | '+esc(row.get("predicted_source"))+'</p>'+
                       '<p>Context precision: '+esc(num(final_row.get("context_precision"),"%",100))+
                       ' · Context recall: '+esc(num(final_row.get("context_recall"),"%",100))+'</p>'+
                       '<h3>Reference</h3><pre>'+esc(row.get("expected"))+'</pre><h3>Generated answer</h3><pre>'+
                       esc(row.get("actual"))+'</pre><h3>Judge feedback</h3><pre>'+esc(row.get("judge_feedback"))+'</pre></details>')
    else:
        out.append('<p class="muted">No question-level records yet.</p>')
    out.append('<h2>Trace explorer</h2><p class="muted">Expand a run to inspect nested stages, errors, skipped stages, fallback events and costs. Timelines include evaluation work; answer latency excludes judges.</p>')
    for trace in reversed(traces):
        out.append(trace_details(trace))
    if not traces:
        out.append('<p class="muted">No matching benchmark trace captured yet.</p>')
    if query_traces:
        out.append('<h3>Recent chat traces (latest 20)</h3>')
        out.extend(trace_details(t) for t in reversed(query_traces[-20:]))
    out.append('</section>')
    return ''.join(out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=7861)
    parser.add_argument("--host",default="127.0.0.1")
    parser.add_argument("--results",default="evaluation_results.json")
    parser.add_argument("--traces",default=None)
    args=parser.parse_args()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if urlsplit(self.path).path not in ("/","/index.html"):
                self.send_error(404); return
            body=('<!doctype html><html lang="en"><head><meta charset="utf-8">'
                  '<meta name="viewport" content="width=device-width,initial-scale=1">'
                  '<title>Adv-RAG evaluation</title></head><body style="margin:0;background:#eef3f8">'
                  '<main style="max-width:1320px;margin:auto;padding:16px">'
                  '<a href="/">Refresh evaluation</a>'+
                  render_dashboard(args.results,args.traces)+'</main></body></html>').encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type","text/html; charset=utf-8")
            self.send_header("Cache-Control","no-store")
            self.send_header("Content-Length",str(len(body)))
            self.end_headers(); self.wfile.write(body)
    print(f"Dashboard: http://{args.host}:{args.port}")
    ThreadingHTTPServer((args.host,args.port),Handler).serve_forever()


if __name__=="__main__":
    main()
