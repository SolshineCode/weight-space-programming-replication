"""HTTP CONNECT allowlist proxy on a UNIX socket (standard library only). Runs OUTSIDE the sandbox; the sandbox has no network interface except
loopback and reaches this socket through tcp_bridge.py. Only CONNECT to an exactly allowed host:port is tunnelled; everything else gets 403.
Every attempt (allowed or denied) is appended to --log as JSON, so 'nothing went to api.anthropic.com' is checkable from the record.
  connect_proxy.py --socket RUN/sock/proxy.sock --allow api.z.ai:443 [--allow host:port ...] [--resolve host=ip ...] --log RUN/proxy.jsonl"""
import argparse, json, os, socket, socketserver, threading, time

def pipe(a, b):
    try:
        while True:
            d = a.recv(65536)
            if not d: break
            b.sendall(d)
    except OSError: pass
    finally:
        for s in (a, b):
            try: s.shutdown(socket.SHUT_RDWR)
            except OSError: pass

class H(socketserver.StreamRequestHandler):
    def log(self, **k):
        with self.server.lock: open(self.server.logp, "a").write(json.dumps(dict(t=time.time(), **k)) + "\n")
    def handle(self):
        try: line = self.rfile.readline(4096).decode("latin1").strip()
        except OSError: return
        while True:   # drain the headers
            h = self.rfile.readline(8192)
            if h in (b"\r\n", b"\n", b""): break
        parts = line.split()
        if len(parts) != 3 or parts[0].upper() != "CONNECT": self.log(req=line[:200], ok=False, why="not CONNECT"); self.wfile.write(b"HTTP/1.1 405 CONNECT only\r\n\r\n"); return
        target = parts[1].lower()
        if target not in self.server.allow: self.log(target=target, ok=False, why="not allowlisted"); self.wfile.write(b"HTTP/1.1 403 Forbidden\r\n\r\n"); return
        host, port = target.rsplit(":", 1)
        try: up = socket.create_connection((self.server.resolve.get(host, host), int(port)), timeout=30)
        except OSError as e: self.log(target=target, ok=False, why="upstream: %s" % e); self.wfile.write(b"HTTP/1.1 502 Bad Gateway\r\n\r\n"); return
        up.settimeout(None); self.log(target=target, ok=True); self.wfile.write(b"HTTP/1.1 200 Connection established\r\n\r\n"); self.wfile.flush()
        t = threading.Thread(target=pipe, args=(up, self.connection), daemon=True); t.start(); pipe(self.connection, up); t.join(); up.close()

class S(socketserver.ThreadingMixIn, socketserver.UnixStreamServer): daemon_threads = True

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--socket", required=True); ap.add_argument("--allow", action="append", default=[], help="host:port (exact); none = every CONNECT refused (relay runs)")
    ap.add_argument("--resolve", action="append", default=[], help="host=ip override (tests: map a fake host to 127.0.0.1)"); ap.add_argument("--log", required=True); a = ap.parse_args()
    if os.path.exists(a.socket): os.remove(a.socket)
    s = S(a.socket, H); s.allow = {x.lower() for x in a.allow}; s.resolve = dict(r.lower().split("=", 1) for r in a.resolve); s.logp = a.log; s.lock = threading.Lock(); os.chmod(a.socket, 0o600)
    print("READY", flush=True); s.serve_forever()
if __name__ == "__main__": main()
