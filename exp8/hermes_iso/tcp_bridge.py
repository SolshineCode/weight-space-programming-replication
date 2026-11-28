"""Runs INSIDE the sandbox (system python3, standard library only): listens on 127.0.0.1:PORT, relays every connection to the proxy's unix socket,
then runs the given command and exits with its status.   tcp_bridge.py PORT /sock/proxy.sock [PORT2 /sock/other.sock ...] -- cmd args...
(2026-11-26: extra PORT SOCK pairs, used for the model-API relay api_relay.py at 127.0.0.1:8788 -> /sock/api.sock.)"""
import os, signal, socket, subprocess, sys, threading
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
def serve(l, path):
    while True:
        c, _ = l.accept()
        try: u = socket.socket(socket.AF_UNIX); u.connect(path)
        except OSError: c.close(); continue
        threading.Thread(target=pipe, args=(c, u), daemon=True).start(); threading.Thread(target=pipe, args=(u, c), daemon=True).start()
i = sys.argv.index("--"); pairs = sys.argv[1:i]; cmd = sys.argv[i + 1:]
for port, path in zip(pairs[0::2], pairs[1::2]):
    l = socket.socket(); l.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); l.bind(("127.0.0.1", int(port))); l.listen(64)
    threading.Thread(target=serve, args=(l, path), daemon=True).start()
p = subprocess.Popen(cmd)
for sg in (signal.SIGTERM, signal.SIGINT): signal.signal(sg, lambda n, f: p.send_signal(n))
sys.exit(p.wait())
