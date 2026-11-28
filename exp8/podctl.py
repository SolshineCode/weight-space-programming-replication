"""Local helper for the pod agent: python podctl.py sh "<cmd>" | bg <name> "<cmd>" | put <local> <remote> | get <remote> <local>   (reads token from the scratchpad file)"""
import json, os, sys, urllib.request
POD = os.environ.get("POD_ID", "tg234i9ml8xil5"); URL = f"https://{POD}-8000.proxy.runpod.net"
TOK = open("/tmp/claude-1000/-home-darkstar/95f82cfb-c645-44d6-9812-d1bb8361d2eb/scratchpad/agent_token").read().strip()
def call(method, path, data=None, ctype="application/json", timeout=100):
    req = urllib.request.Request(URL + path, data=data, method=method, headers={"X-Token": TOK, "Content-Type": ctype, "User-Agent": "wsp-podctl/1"})
    with urllib.request.urlopen(req, timeout=timeout) as r: return r.read()
if __name__ == "__main__":
    c = sys.argv[1]
    if c == "sh": print(json.loads(call("POST", "/sh", json.dumps({"cmd": sys.argv[2], "timeout": 80}).encode()))["out"])
    elif c == "bg": print(call("POST", "/sh", json.dumps({"cmd": sys.argv[3], "bg": True, "name": sys.argv[2]}).encode()).decode())
    elif c == "put": print(call("PUT", "/file?path=" + sys.argv[3], open(sys.argv[2], "rb").read(), "application/octet-stream").decode())
    elif c == "get": open(sys.argv[3], "wb").write(call("GET", "/file?path=" + sys.argv[2]))
