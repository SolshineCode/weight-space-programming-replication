"""Stdio MCP server 'wsp' that forwards every tool call to the WSP daemon's unix socket (exp8/wsp_daemon.py). No state, no logic.
Run with the Hermes venv's Python (has mcp 1.28.1):  WSP_SOCKET=<run_dir>/wsp.sock  python mcp_shim.py   (or --socket PATH)
Tool schemas come from the daemon (one source of truth). Input validation is off here so the daemon can repair and log malformed arguments."""
import asyncio, json, os, socket, sys
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

SOCK = os.environ.get("WSP_SOCKET") or (sys.argv[sys.argv.index("--socket") + 1] if "--socket" in sys.argv else None)
if not SOCK: sys.exit("set WSP_SOCKET or pass --socket PATH")

def rpc(req, timeout=None):
    """One request on a fresh connection (a killed shim therefore never leaves a half-used connection behind)."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as c:
        c.settimeout(timeout); c.connect(SOCK); c.sendall((json.dumps(req) + "\n").encode()); buf = b""
        while not buf.endswith(b"\n"):
            chunk = c.recv(1 << 20)
            if not chunk: raise ConnectionError("daemon closed the connection")
            buf += chunk
    return json.loads(buf)

server = Server("wsp")

@server.list_tools()
async def list_tools():
    r = await asyncio.to_thread(rpc, {"op": "tools"}, 30)
    return [types.Tool(name=t["name"], description=t["description"], inputSchema=t["inputSchema"]) for t in r["tools"]]

@server.call_tool(validate_input=False)
async def call_tool(name, arguments):
    r = await asyncio.to_thread(rpc, {"op": "call", "name": name, "arguments": arguments})   # no timeout: a held call waits for the driver
    if not r.get("ok"): raise RuntimeError(r.get("error", "daemon error"))
    if r.get("is_error"): raise RuntimeError(r["text"])
    return [types.TextContent(type="text", text=r["text"])]

async def main():
    async with stdio_server() as (rd, wr): await server.run(rd, wr, server.create_initialization_options())

if __name__ == "__main__": asyncio.run(main())
