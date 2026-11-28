snowballstemmer 3.1.1 (pure Python, BSD), unpacked from the wheel pinned in ~/.hermes/hermes-agent/uv.lock
(sha256 7e207fa178741da09cdee59d3ecec3827ad5f92b1fc5c9ff3755b639f71f5752, verified 2026-11-24).
Why: the installed Hermes code (commit 8f81791) imports it unconditionally when a tool round runs (tools/tool_search_catalog.py), but the venv at
~/.hermes/hermes-agent/venv (Python 3.11, built 2026-07-05, .python-version now says 3.14) does not have it, so EVERY tool call crashes
("No module named 'snowballstemmer'"). We do not touch the venv; sandbox.sh binds this directory read-only at /opt/wsp/pylib and run_hermes.sh puts it on PYTHONPATH.
