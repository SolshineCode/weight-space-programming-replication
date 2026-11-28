"""Shared pieces of the two fake model servers: self-signed TLS for model.test, request log, scripted steps. Standard library (+ the openssl binary for the cert)."""
import json, os, ssl, subprocess, threading, time
def make_cert(d):
    """Self-signed cert for model.test / 127.0.0.1 in dir d; returns (cert, key). The sandbox trusts it only through sandbox.sh --extra-ca."""
    c, k = d + "/model.test.pem", d + "/model.test.key"
    if not os.path.exists(c):
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", k, "-out", c, "-days", "2", "-subj", "/CN=model.test",
                        "-addext", "subjectAltName=DNS:model.test,IP:127.0.0.1"], check=True, capture_output=True)
    return c, k
class Stub:
    """script: list of steps; step = {"tool": short_name, "args": {...}, "thinking": "..."} or {"text": "...", "thinking": "..."}. The cursor advances once per MAIN request
    (one whose tool list contains a tool ending in run_python); other requests (title/quota/helper calls) get a short text reply and are logged with main=false."""
    def __init__(s, script, log_path): s.script = script; s.i = 0; s.lock = threading.Lock(); s.log_path = log_path; s.n = 0
    def log(s, rec):
        with s.lock: open(s.log_path, "a").write(json.dumps(rec) + "\n")
    def next_step(s, main):
        with s.lock:
            if not main: return {"text": "ok"}, None
            st = s.script[s.i] if s.i < len(s.script) else {"text": "(script exhausted)"}; k = s.i; s.i += 1; return st, k
def serve(handler_cls, stub, port, cert, key, plain=False):
    from http.server import ThreadingHTTPServer
    ThreadingHTTPServer.daemon_threads = True; ThreadingHTTPServer.request_queue_size = 64
    class Quiet(ThreadingHTTPServer):
        def handle_error(self, request, client_address): pass   # a killed scaffold (handoff, cap) closes its stream mid-reply: not an error
    srv = Quiet(("127.0.0.1", port), handler_cls); srv.stub = stub
    if not plain:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); ctx.load_cert_chain(cert, key); srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    return srv
def find_tool(tools, short):
    for n in tools:
        if n == short or n.endswith("__" + short) or n.endswith("_" + short): return n
    return short
