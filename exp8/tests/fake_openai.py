"""OpenAI chat-completions stub for test 2 (scaffold B, Hermes). Fixed script of tool_calls / text replies with reasoning_content; logs every request body.
  fake_openai.py --script script.json --log requests.jsonl --port 18444 --cert-dir DIR     (HTTPS, host model.test)"""
import argparse, json, sys, os, time
from http.server import BaseHTTPRequestHandler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fake_common import Stub, make_cert, serve, find_tool

def chunk(cid, model, delta, finish=None, usage=None):
    d = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage is not None: d["usage"] = usage
    return ("data: %s\n\n" % json.dumps(d)).encode()
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(s, *a): pass
    def _send(s, code, obj):
        b = json.dumps(obj).encode(); s.send_response(code); s.send_header("Content-Type", "application/json"); s.send_header("Content-Length", str(len(b))); s.end_headers(); s.wfile.write(b)
    def do_GET(s):
        s.server.stub.log({"t": time.time(), "method": "GET", "path": s.path, "main": False})
        s._send(200, {"object": "list", "data": [{"id": "fake-glm", "object": "model", "created": 0, "owned_by": "fake", "context_length": 1000000}]})
    def do_POST(s):
        st = s.server.stub; raw = s.rfile.read(int(s.headers.get("Content-Length") or 0))
        try: body = json.loads(raw or b"{}")
        except Exception: body = {"_unparsed": raw[:2000].decode("latin1")}
        hdr = {k.lower(): v for k, v in s.headers.items()}
        tools = [(t.get("function") or {}).get("name") for t in body.get("tools") or []]; main = any((n or "").endswith("run_python") for n in tools) and s.path.endswith("/chat/completions")
        step, k = st.next_step(main); st.n += 1; cid = "chatcmpl-fake-%04d" % st.n; model = body.get("model", "fake")
        usage_in = max(1, len(raw) // 4); msg = {"role": "assistant", "content": step.get("text") if "tool" not in step else None}
        if step.get("thinking"): msg["reasoning_content"] = step["thinking"]
        if "tool" in step: msg["tool_calls"] = [{"id": "call_fake_%04d" % st.n, "type": "function", "function": {"name": find_tool(tools, step["tool"]), "arguments": json.dumps(step.get("args", {}))}}]
        finish = "tool_calls" if "tool" in step else "stop"; out_tok = 20 + len(json.dumps(msg)) // 4; usage = {"prompt_tokens": usage_in, "completion_tokens": out_tok, "total_tokens": usage_in + out_tok}
        st.log({"t": time.time(), "method": "POST", "path": s.path, "main": main, "step": k, "auth_present": bool(hdr.get("authorization")), "headers": {x: hdr.get(x) for x in ("user-agent",)}, "tools": tools, "stream": bool(body.get("stream")), "body": body, "reply": msg, "usage_in": usage_in, "usage_out": out_tok})
        if not body.get("stream"): return s._send(200, {"id": cid, "object": "chat.completion", "created": int(time.time()), "model": model, "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage})
        s.send_response(200); s.send_header("Content-Type", "text/event-stream"); s.send_header("Cache-Control", "no-cache"); s.send_header("Transfer-Encoding", "chunked"); s.end_headers()
        def w(b): s.wfile.write(("%x\r\n" % len(b)).encode() + b + b"\r\n"); s.wfile.flush()
        w(chunk(cid, model, {"role": "assistant", "content": ""}))
        if msg.get("reasoning_content"): w(chunk(cid, model, {"reasoning_content": msg["reasoning_content"]}))
        if msg.get("content"): w(chunk(cid, model, {"content": msg["content"]}))
        for j, tc in enumerate(msg.get("tool_calls") or []):
            w(chunk(cid, model, {"tool_calls": [{"index": j, "id": tc["id"], "type": "function", "function": {"name": tc["function"]["name"], "arguments": ""}}]}))
            a = tc["function"]["arguments"]; h = len(a) // 2
            for part in (a[:h], a[h:]): w(chunk(cid, model, {"tool_calls": [{"index": j, "function": {"arguments": part}}]}))
        w(chunk(cid, model, {}, finish))
        if (body.get("stream_options") or {}).get("include_usage"): w(chunk(cid, model, {}, None, usage))
        w(b"data: [DONE]\n\n"); s.wfile.write(b"0\r\n\r\n"); s.wfile.flush()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--script", required=True); ap.add_argument("--log", required=True); ap.add_argument("--port", type=int, default=18444); ap.add_argument("--cert-dir", required=True); ap.add_argument("--plain", action="store_true"); a = ap.parse_args()
    os.makedirs(a.cert_dir, exist_ok=True); c, k = make_cert(a.cert_dir)
    srv = serve(H, Stub(json.load(open(a.script)), a.log), a.port, c, k, a.plain); print("READY %d" % a.port, flush=True); srv.serve_forever()
