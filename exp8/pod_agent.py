"""Tiny token-protected command/file agent for a disposable GPU pod (the RunPod tools here cannot ssh).
Holds NO secrets. Dead-man switch: the process exits (container stops, billing ends) after MAX_HOURS of uptime or IDLE_MIN idle minutes.
  GET /health   POST /sh {cmd, bg, name, timeout}   GET /file?path=   PUT /file?path=   header X-Token"""
import hmac, json, os, subprocess, sys, threading, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
TOKEN = os.environ["AGENT_TOKEN"]; MAX_H = float(os.environ.get("MAX_HOURS", "6")); IDLE_M = float(os.environ.get("IDLE_MIN", "30"))
T0 = time.time(); LAST = [time.time()]; BUSY = [0]
WORK = os.environ.get("WORKDIR", "/work"); os.makedirs(WORK + "/logs", exist_ok=True)
def watchdog():
    while True:
        time.sleep(20)
        bg = subprocess.run("pgrep -f 'bgjob_' >/dev/null && echo 1 || echo 0", shell=True, capture_output=True, text=True).stdout.strip() == "1"
        if time.time() - T0 > MAX_H * 3600 or (not bg and not BUSY[0] and time.time() - LAST[0] > IDLE_M * 60):
            print("watchdog: exiting", flush=True); os._exit(0)
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _auth(self):
        if not hmac.compare_digest(self.headers.get("X-Token", ""), TOKEN):
            self.send_response(401); self.end_headers(); return False
        LAST[0] = time.time(); return True
    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        u = urllib.parse.urlparse(self.url if hasattr(self, "url") else self.path)
        if u.path == "/health": return self._send(200, {"ok": True, "uptime_s": round(time.time() - T0)})
        if not self._auth(): return
        if u.path == "/file":
            p = urllib.parse.parse_qs(u.query)["path"][0]
            if not os.path.isfile(p): return self._send(404, {"error": "no such file"})
            return self._send(200, open(p, "rb").read(), "application/octet-stream")
        self._send(404, {"error": "unknown"})
    def do_PUT(self):
        if not self._auth(): return
        u = urllib.parse.urlparse(self.path); p = urllib.parse.parse_qs(u.query)["path"][0]
        n = int(self.headers.get("Content-Length", 0)); data = self.rfile.read(n)
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True); open(p, "wb").write(data); self._send(200, {"ok": True, "bytes": len(data)})
    def do_POST(self):
        if not self._auth(): return
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        cmd = req["cmd"]
        if req.get("bg"):
            name = req.get("name", "job%d" % int(time.time())); log = f"{WORK}/logs/{name}.log"
            subprocess.Popen(f"exec -a bgjob_{name} bash -c {json.dumps(cmd)} > {log} 2>&1", shell=True, executable="/bin/bash", start_new_session=True)
            return self._send(200, {"started": name, "log": log})
        BUSY[0] += 1
        try:
            p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=min(float(req.get("timeout", 80)), 85))
            self._send(200, {"rc": p.returncode, "out": (p.stdout + p.stderr)[-20000:]})
        except subprocess.TimeoutExpired:
            self._send(200, {"rc": None, "out": "[timeout]"})
        finally: BUSY[0] -= 1
threading.Thread(target=watchdog, daemon=True).start()
ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("PORT", 8000))), H).serve_forever()
