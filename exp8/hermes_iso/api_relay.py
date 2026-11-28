"""Model-API relay (standard library only). Runs OUTSIDE the sandbox, next to connect_proxy.py. Added 2026-11-26 for OpenRouter runs.
Why: Claude Code cannot send OpenRouter's per-request "provider" routing object, and without it OpenRouter picks among ~55 hosts of the
same model, many of them fp4 (the GLM-5.3 problem). The relay:
  - listens on a UNIX socket (the sandbox reaches it through tcp_bridge.py as plain http://127.0.0.1:PORT; no TLS inside the sandbox needed)
  - for POST .../messages: checks the model id is exactly --model (else 400), overwrites body["provider"] with --provider-json
  - replaces the client's credentials with the real key, read from this process's environment (--key-env); the sandbox only ever has a dummy
  - forwards over HTTPS to --upstream (e.g. https://openrouter.ai/api) and streams the response back unchanged
  - appends one JSON line per request to --log: path, model, status, provider that served it, generation id, usage incl. OpenRouter's cost.
    A served provider not in --expect-provider is logged as provider_ok=false (the driver checks this and stops the run).
  api_relay.py --socket RUN/sock/api.sock --upstream https://openrouter.ai/api --key-env OPENROUTER_API_KEY --model deepseek/deepseek-v4.1-flash-1017
               --provider-json '{"only":["deepinfra"],"quantizations":["fp8"],"allow_fallbacks":false}' --expect-provider DeepInfra --log RUN/api_relay.jsonl"""
import argparse, http.client, json, os, socketserver, threading, time, urllib.parse

DROP_REQ = {"host", "authorization", "x-api-key", "content-length", "connection", "proxy-connection", "keep-alive", "accept-encoding", "transfer-encoding"}
DROP_RESP = {"transfer-encoding", "connection", "keep-alive", "content-length", "set-cookie"}

class H(socketserver.StreamRequestHandler):
    def log(s, **k):
        with s.server.lock:
            with open(s.server.a.log, "a") as f: f.write(json.dumps(dict(t=time.time(), **k)) + "\n")
    def reply(s, code, obj):
        b = json.dumps(obj).encode()
        s.wfile.write(b"HTTP/1.1 %d X\r\ncontent-type: application/json\r\ncontent-length: %d\r\nconnection: close\r\n\r\n" % (code, len(b)) + b); s.wfile.flush()
    def handle(s):
        a = s.server.a
        line = s.rfile.readline(8192).decode("latin1").strip()
        if not line: return
        try: method, path, _ = line.split(" ", 2)
        except ValueError: return s.reply(400, {"error": "bad request line"})
        hdr = []; clen = 0; chunked = False
        while True:
            h = s.rfile.readline(65536)
            if h in (b"\r\n", b"\n", b""): break
            k, _, v = h.decode("latin1").partition(":"); k = k.strip(); v = v.strip(); kl = k.lower()
            if kl == "content-length": clen = int(v)
            if kl == "transfer-encoding" and "chunked" in v.lower(): chunked = True
            if kl not in DROP_REQ: hdr.append((k, v))
        if chunked:
            body = b""
            while True:
                n = int(s.rfile.readline().split(b";")[0].strip() or b"0", 16)
                if n == 0: s.rfile.readline(); break
                body += s.rfile.read(n); s.rfile.readline()
        else: body = s.rfile.read(clen) if clen else b""
        rec = {"method": method, "path": path}
        if method == "POST" and path.split("?")[0].endswith("/messages"):
            try: j = json.loads(body)
            except Exception: s.log(**rec, status=400, why="body not JSON"); return s.reply(400, {"error": "relay: body not JSON"})
            rec["model"] = j.get("model")
            if j.get("model") != a.model: s.log(**rec, status=400, why="model not allowed"); return s.reply(400, {"error": "relay: model %r not allowed" % j.get("model")})
            if a.provider_json: j["provider"] = json.loads(a.provider_json)
            rec.update(stream=bool(j.get("stream")), max_tokens=j.get("max_tokens"), thinking=j.get("thinking"), n_messages=len(j.get("messages") or []))
            body = json.dumps(j).encode()
        u = urllib.parse.urlsplit(a.upstream)
        hdr += [("Authorization", "Bearer " + os.environ.get(a.key_env, "")), ("Content-Length", str(len(body))), ("Accept-Encoding", "identity")]
        t0 = time.time()
        try:
            c = http.client.HTTPSConnection(u.hostname, u.port or 443, timeout=a.timeout)
            c.putrequest(method, u.path.rstrip("/") + path, skip_host=False, skip_accept_encoding=True)
            for k, v in hdr: c.putheader(k, v)
            c.endheaders(body); r = c.getresponse()
        except Exception as e:
            s.log(**rec, status=502, why="upstream: %r" % e); return s.reply(502, {"type": "error", "error": {"type": "api_error", "message": "relay upstream: %r" % e}})
        rec.update(status=r.status, gen_id=r.getheader("x-generation-id"), provider_hdr=r.getheader("x-provider-name"))
        out = "HTTP/1.1 %d %s\r\n" % (r.status, r.reason) + "".join("%s: %s\r\n" % (k, v) for k, v in r.getheaders() if k.lower() not in DROP_RESP) + "connection: close\r\n\r\n"
        try: s.wfile.write(out.encode("latin1")); s.wfile.flush()
        except OSError: c.close(); s.log(**rec, why="client gone"); return
        buf = b""; nbytes = 0; usage = None; provider = None; err = None
        try:
            while True:
                d = r.read1(65536)
                if not d: break
                nbytes += len(d)
                try: s.wfile.write(d); s.wfile.flush()
                except OSError: err = "client gone"; break
                buf = (buf + d)[-262144:]   # keep the tail: message_start is small and early; scan lines as they complete
                while b"\n" in buf:
                    ln, buf = buf.split(b"\n", 1)
                    if ln.startswith(b"data:") and (b'"message_start"' in ln or b'"message_delta"' in ln):
                        try: ev = json.loads(ln[5:])
                        except Exception: continue
                        if ev.get("type") == "message_start": provider = (ev.get("message") or {}).get("provider") or provider
                        if ev.get("type") == "message_delta": usage = ev.get("usage") or usage
        except Exception as e: err = "upstream read: %r" % e
        if not rec.get("stream") and r.status == 200:   # non-streamed: one JSON body
            try: j = json.loads(buf); provider = j.get("provider") or provider; usage = j.get("usage") or usage
            except Exception: pass
        c.close()
        prov = provider or rec.get("provider_hdr")
        ok = (not a.expect_provider) or (r.status != 200) or (prov in a.expect_provider)
        s.log(**rec, provider=prov, provider_ok=ok, bytes=nbytes, secs=round(time.time() - t0, 2), usage=usage, err=err)

class S(socketserver.ThreadingMixIn, socketserver.UnixStreamServer): daemon_threads = True

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--socket", required=True); ap.add_argument("--upstream", required=True); ap.add_argument("--key-env", required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--provider-json", default=""); ap.add_argument("--expect-provider", action="append", default=[])
    ap.add_argument("--log", required=True); ap.add_argument("--timeout", type=float, default=3000); a = ap.parse_args()
    if not os.environ.get(a.key_env): raise SystemExit("api_relay: $%s is empty" % a.key_env)
    if a.provider_json: json.loads(a.provider_json)
    if os.path.exists(a.socket): os.remove(a.socket)
    s = S(a.socket, H); s.a = a; s.lock = threading.Lock(); os.chmod(a.socket, 0o600)
    print("READY", flush=True); s.serve_forever()
if __name__ == "__main__": main()
