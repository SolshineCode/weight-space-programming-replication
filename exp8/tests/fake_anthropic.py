"""Anthropic Messages API stub for test 2 (scaffold A, Claude Code). Plays a fixed script of tool_use / text replies with thinking blocks and logs every request body.
  fake_anthropic.py --script script.json --log requests.jsonl --port 18443 --cert-dir DIR     (HTTPS, host model.test)"""
import argparse, json, sys, os, time
from http.server import BaseHTTPRequestHandler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fake_common import Stub, make_cert, serve, find_tool

def sse(ev, data): return ("event: %s\ndata: %s\n\n" % (ev, json.dumps(data))).encode()
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(s, *a): pass
    def _send(s, code, obj):
        b = json.dumps(obj).encode(); s.send_response(code); s.send_header("Content-Type", "application/json"); s.send_header("Content-Length", str(len(b))); s.end_headers(); s.wfile.write(b)
    def do_GET(s):
        s.server.stub.log({"t": time.time(), "method": "GET", "path": s.path, "main": False}); s._send(200, {"data": [], "has_more": False})
    def do_POST(s):
        st = s.server.stub; raw = s.rfile.read(int(s.headers.get("Content-Length") or 0))
        try: body = json.loads(raw or b"{}")
        except Exception: body = {"_unparsed": raw[:2000].decode("latin1")}
        hdr = {k.lower(): v for k, v in s.headers.items()}
        auth = {"x-api-key": bool(hdr.get("x-api-key")), "authorization": (hdr.get("authorization") or "")[:14]}   # presence only; never the secret
        tools = [t.get("name") for t in body.get("tools") or []]; main = any(n.endswith("run_python") for n in tools) and s.path.startswith("/v1/messages")
        if s.path.startswith("/v1/messages/count_tokens"):
            st.log({"t": time.time(), "method": "POST", "path": s.path, "main": False, "auth": auth, "body": body}); return s._send(200, {"input_tokens": 100})
        step, k = st.next_step(main); st.n += 1; mid = "msg_fake_%04d" % st.n
        usage_in = max(1, len(raw) // 4)
        content = []
        if step.get("thinking"): content.append({"type": "thinking", "thinking": step["thinking"], "signature": "FAKESIG-%s" % k})
        if "tool" in step: content.append({"type": "tool_use", "id": "toolu_fake_%04d" % st.n, "name": find_tool(tools, step["tool"]), "input": step.get("args", {})})
        else: content.append({"type": "text", "text": step.get("text", "")})
        stop = "tool_use" if "tool" in step else "end_turn"; out_tok = 20 + sum(len(json.dumps(c)) for c in content) // 4
        st.log({"t": time.time(), "method": "POST", "path": s.path, "main": main, "step": k, "auth": auth, "headers": {x: hdr.get(x) for x in ("anthropic-version", "anthropic-beta", "user-agent", "x-app")}, "tools": tools, "stream": bool(body.get("stream")), "body": body, "reply": content, "usage_in": usage_in, "usage_out": out_tok})
        usage = {"input_tokens": usage_in, "output_tokens": out_tok, "cache_creation_input_tokens": None, "cache_read_input_tokens": 0}   # None, as OpenRouter sends (2026-11-26)
        if not body.get("stream"): return s._send(200, {"id": mid, "type": "message", "role": "assistant", "model": body.get("model", "fake"), "content": content, "stop_reason": stop, "stop_sequence": None, "usage": usage})
        s.send_response(200); s.send_header("Content-Type", "text/event-stream"); s.send_header("Cache-Control", "no-cache"); s.send_header("Transfer-Encoding", "chunked"); s.end_headers()
        def w(b): s.wfile.write(("%x\r\n" % len(b)).encode() + b + b"\r\n"); s.wfile.flush()
        w(sse("message_start", {"type": "message_start", "message": {"id": mid, "type": "message", "role": "assistant", "model": body.get("model", "fake"), "content": [], "stop_reason": None, "stop_sequence": None, "usage": dict(usage, output_tokens=1)}}))
        for i, c in enumerate(content):
            if c["type"] == "thinking":
                w(sse("content_block_start", {"type": "content_block_start", "index": i, "content_block": {"type": "thinking", "thinking": ""}}))
                w(sse("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "thinking_delta", "thinking": c["thinking"]}}))
                w(sse("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "signature_delta", "signature": c["signature"]}}))
            elif c["type"] == "text":
                w(sse("content_block_start", {"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}}))
                w(sse("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": c["text"]}}))
            else:
                w(sse("content_block_start", {"type": "content_block_start", "index": i, "content_block": {"type": "tool_use", "id": c["id"], "name": c["name"], "input": {}}}))
                js = json.dumps(c["input"]); h = len(js) // 2
                for part in (js[:h], js[h:]): w(sse("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": part}}))
            w(sse("content_block_stop", {"type": "content_block_stop", "index": i}))
        w(sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": out_tok}}))
        w(sse("message_stop", {"type": "message_stop"})); s.wfile.write(b"0\r\n\r\n"); s.wfile.flush()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--script", required=True); ap.add_argument("--log", required=True); ap.add_argument("--port", type=int, default=18443); ap.add_argument("--cert-dir", required=True); ap.add_argument("--plain", action="store_true"); a = ap.parse_args()
    os.makedirs(a.cert_dir, exist_ok=True); c, k = make_cert(a.cert_dir)
    srv = serve(H, Stub(json.load(open(a.script)), a.log), a.port, c, k, a.plain); print("READY %d" % a.port, flush=True); srv.serve_forever()
