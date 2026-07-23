"""Dependency-free local web playground."""

from __future__ import annotations

import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast
from urllib.parse import urlparse

from cyra.ai import AI
from cyra.types import Optimize
from cyra.workflow import Workflow

MAX_BODY_BYTES = 1_048_576


class PlaygroundServer(ThreadingHTTPServer):
    """Threading HTTP server carrying one shared AI instance."""

    daemon_threads = True

    def __init__(self, address: tuple[str, int], ai: AI) -> None:
        super().__init__(address, PlaygroundHandler)
        self.ai = ai


class PlaygroundHandler(BaseHTTPRequestHandler):
    """Minimal JSON API and static single-page UI."""

    server: PlaygroundServer

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            self._bytes(HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/models":
            self._json(
                {"models": [item.model_dump(mode="json") for item in self.server.ai.models()]}
            )
            return
        if path == "/api/stats":
            stats = self.server.ai.stats()
            self._json({key: value.model_dump(mode="json") for key, value in stats.items()})
            return
        self._json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            payload = self._body()
            if path == "/api/ask":
                self._ask(payload)
            elif path == "/api/compare":
                self._compare(payload)
            elif path == "/api/workflow":
                self._workflow(payload)
            else:
                self._json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
        except (ValueError, TypeError, KeyError) as exc:
            self._json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._json(
                {"error": f"{type(exc).__name__}: {exc}"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def _ask(self, payload: dict[str, Any]) -> None:
        prompt = str(payload.get("prompt", "")).strip()
        if not prompt:
            raise ValueError("prompt is required")
        response = self.server.ai.ask(
            prompt,
            provider=_optional(payload.get("provider")),
            model=_optional(payload.get("model")),
            optimize=cast(Optimize, str(payload.get("optimize", "balanced"))),
            guard=bool(payload.get("guard", False)),
            return_response=True,
        )
        self._json(response.model_dump(mode="json", exclude={"raw"}))

    def _compare(self, payload: dict[str, Any]) -> None:
        prompt = str(payload.get("prompt", "")).strip()
        models = payload.get("models")
        if not prompt or not isinstance(models, list) or not models:
            raise ValueError("prompt and at least one model are required")
        results: list[dict[str, Any]] = []
        for item in models[:6]:
            if not isinstance(item, dict):
                continue
            try:
                response = self.server.ai.ask(
                    prompt,
                    provider=str(item["provider"]),
                    model=str(item["model"]),
                    use_cache=False,
                    return_response=True,
                )
                results.append(response.model_dump(mode="json", exclude={"raw"}))
            except Exception as exc:
                results.append(
                    {
                        "provider": item.get("provider"),
                        "model": item.get("model"),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        self._json({"results": results})

    def _workflow(self, payload: dict[str, Any]) -> None:
        prompts = payload.get("prompts")
        if not isinstance(prompts, list) or not prompts:
            raise ValueError("prompts must be a non-empty list")
        workflow = Workflow(self.server.ai)
        for prompt in prompts[:20]:
            workflow.prompt(str(prompt))
        result = workflow.execute()
        self._json({"result": result})

    def _body(self) -> dict[str, Any]:
        raw_length = self.headers.get("Content-Length", "0")
        length = int(raw_length)
        if length <= 0 or length > MAX_BODY_BYTES:
            raise ValueError("Request body is empty or too large")
        parsed = json.loads(self.rfile.read(length))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def _json(self, value: Any, *, status: HTTPStatus = HTTPStatus.OK) -> None:
        self._bytes(
            json.dumps(value, ensure_ascii=False).encode("utf-8"),
            "application/json; charset=utf-8",
            status=status,
        )

    def _bytes(
        self,
        value: bytes,
        content_type: str,
        *,
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(value)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'",
        )
        self.end_headers()
        self.wfile.write(value)

    def log_message(self, format: str, *args: object) -> None:
        """Keep the CLI quiet except for startup and fatal errors."""


def run_playground(
    ai: AI | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
    open_browser: bool = True,
) -> None:
    """Run the local playground until interrupted."""
    engine = ai or AI()
    server = PlaygroundServer((host, port), engine)
    url = f"http://{host}:{port}"
    print(f"Cyra Playground: {url}")
    if open_browser:
        threading.Timer(0.4, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        engine.close()


def _optional(value: object) -> str | None:
    text = str(value or "").strip()
    return text or None


HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Cyra Playground</title>
  <style>
    :root{color-scheme:dark;--bg:#07100f;--panel:#0d1917;--line:#203b36;
      --mint:#5ef2c2;--text:#effff9;--muted:#8fa9a1;--danger:#ff7f8a}
    *{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 15% 0,#12352d 0,transparent 32%),var(--bg);
      color:var(--text);font:15px/1.55 Inter,ui-sans-serif,system-ui,sans-serif}
    main{width:min(1180px,calc(100% - 32px));margin:36px auto}.top{display:flex;justify-content:space-between;align-items:end;margin-bottom:24px}
    h1{font-size:42px;letter-spacing:-2px;margin:0}.mark{color:var(--mint)}.sub{color:var(--muted);margin:4px 0 0}
    .grid{display:grid;grid-template-columns:1.15fr .85fr;gap:18px}.card{background:color-mix(in srgb,var(--panel) 92%,transparent);
      border:1px solid var(--line);border-radius:18px;padding:20px;box-shadow:0 25px 60px #0005}
    label{display:block;color:var(--muted);font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:.09em;margin:13px 0 7px}
    textarea,select,input{width:100%;border:1px solid var(--line);border-radius:11px;padding:12px 13px;background:#07120f;color:var(--text);outline:none}
    textarea{min-height:165px;resize:vertical}textarea:focus,select:focus,input:focus{border-color:var(--mint)}
    .row{display:grid;grid-template-columns:1fr 1fr;gap:10px}.actions{display:flex;gap:10px;margin-top:14px}
    button{border:0;border-radius:11px;padding:11px 16px;background:var(--mint);color:#052019;font-weight:800;cursor:pointer}
    button.alt{background:#18352f;color:var(--text)}button:disabled{opacity:.45;cursor:wait}
    pre{white-space:pre-wrap;word-break:break-word;margin:0;min-height:210px;color:#d9fff3}
    .meta{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}.chip{padding:5px 9px;background:#122721;border:1px solid var(--line);border-radius:99px;color:var(--muted);font-size:12px}
    #models{display:grid;gap:7px;max-height:265px;overflow:auto}.model{display:flex;gap:9px;align-items:center;padding:8px;border:1px solid transparent;border-radius:9px}
    .model:hover{border-color:var(--line);background:#0a1513}.model input{width:auto}.error{color:var(--danger)}
    @media(max-width:800px){.grid{grid-template-columns:1fr}.top{align-items:start;flex-direction:column}h1{font-size:34px}}
  </style>
</head>
<body><main>
  <div class="top"><div><h1><span class="mark">Cyra</span> Playground</h1><p class="sub">Prompt, compare, route, inspect.</p></div>
    <div class="chip" id="status">Loading models…</div></div>
  <div class="grid">
    <section class="card">
      <label for="prompt">Prompt</label>
      <textarea id="prompt" placeholder="Ask anything…">Explain semantic caching in three concise points.</textarea>
      <div class="row"><div><label for="optimize">Optimize</label><select id="optimize">
        <option>balanced</option><option>quality</option><option>speed</option><option>cost</option><option>reasoning</option>
      </select></div><div><label for="selected">Single model</label><select id="selected"><option value="">Auto router</option></select></div></div>
      <div class="actions"><button id="ask">Ask</button><button class="alt" id="compare">Compare selected</button></div>
      <label>Response</label><pre id="output">Ready.</pre><div class="meta" id="meta"></div>
    </section>
    <aside class="card"><label>Models for comparison</label><div id="models"></div>
      <label>Workflow prompts (one per line)</label>
      <textarea id="workflow" style="min-height:105px">Extract the key topic: {result}
Write a one-sentence summary of: {result}</textarea>
      <button class="alt" id="runflow" style="margin-top:12px">Run workflow</button>
    </aside>
  </div>
</main><script>
const $=s=>document.querySelector(s), models=[];
const output=$("#output"), meta=$("#meta");
function busy(v){document.querySelectorAll("button").forEach(b=>b.disabled=v)}
function showError(e){output.className="error";output.textContent=e;meta.innerHTML=""}
function chips(r){meta.innerHTML="";["provider","model","latency_ms","cost_usd","cache_hit"].forEach(k=>{
  if(r[k]!==undefined){const x=document.createElement("span");x.className="chip";x.textContent=`${k}: ${r[k]}`;meta.append(x)}})}
async function post(url,data){const r=await fetch(url,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});
  const j=await r.json();if(!r.ok)throw Error(j.error||r.statusText);return j}
fetch("/api/models").then(r=>r.json()).then(data=>{models.push(...data.models);$("#status").textContent=`${models.length} model routes`;
  models.forEach((m,i)=>{const key=JSON.stringify({provider:m.provider,model:m.model}),o=document.createElement("option");
    o.value=key;o.textContent=`${m.provider} · ${m.model}`;$("#selected").append(o);
    const l=document.createElement("label");l.className="model";l.innerHTML=`<input type="checkbox" data-i="${i}"><span>${m.provider}<br><small>${m.model}</small></span>`;$("#models").append(l)})}).catch(e=>showError(e.message));
$("#ask").onclick=async()=>{busy(true);output.className="";output.textContent="Thinking…";try{const chosen=$("#selected").value?JSON.parse($("#selected").value):{};
  const r=await post("/api/ask",{prompt:$("#prompt").value,optimize:$("#optimize").value,...chosen});output.textContent=r.text;chips(r)}catch(e){showError(e.message)}finally{busy(false)}};
$("#compare").onclick=async()=>{const chosen=[...document.querySelectorAll(".model input:checked")].map(x=>models[+x.dataset.i]);
  if(!chosen.length)return showError("Select at least one comparison model.");busy(true);output.className="";output.textContent="Comparing…";
  try{const r=await post("/api/compare",{prompt:$("#prompt").value,models:chosen});output.textContent=r.results.map(x=>`[${x.provider} · ${x.model}]\\n${x.text||x.error}`).join("\\n\\n");meta.innerHTML=""}catch(e){showError(e.message)}finally{busy(false)}};
$("#runflow").onclick=async()=>{busy(true);output.className="";output.textContent="Running workflow…";try{const prompts=$("#workflow").value.split("\\n").filter(Boolean);
  const r=await post("/api/workflow",{prompts});output.textContent=r.result;meta.innerHTML=""}catch(e){showError(e.message)}finally{busy(false)}};
</script></body></html>"""
