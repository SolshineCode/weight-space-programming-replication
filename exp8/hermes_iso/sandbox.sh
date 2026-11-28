#!/bin/bash
# bubblewrap sandbox for an agent scaffold (Claude Code or Hermes). Plan: docs/plans/glm53_exp8_hermes_plan.md section 4.3.
#   sandbox.sh --run-dir /dev/shm/wsp_hermes/<run> --scaffold claude|hermes [--extra-ca FILE] [--env K=V]... [--pass NAME]... [--ro-extra SRC:DST]... [--proxy-port 3128] [--bridge PORT:SOCKNAME]... -- cmd args...
#   --bridge 8788:api.sock  -> 127.0.0.1:8788 inside reaches /sock/api.sock (api_relay.py outside; added 2026-11-26)
# Inside:  read-only  /usr, minimal /etc (ssl, fake passwd), the scaffold install, the shim, the venv Python the shim needs.
#          writable   /home/sandbox  = <run-dir>/home  (private HOME; Hermes uses /home/sandbox/hermes_home), /tmp (tmpfs)
#          shared     /sock          = <run-dir>/sock   (wsp.sock = the daemon, proxy.sock = the CONNECT allowlist proxy). Nothing else.
# Not visible: /mnt, /media, /run, /var, the rest of /home/darkstar (only the exact bound paths exist), ~/.hermes except hermes-agent, ~/.claude, other /dev/shm.
# Network: --unshare-net. Only loopback exists; tcp_bridge.py relays 127.0.0.1:<proxy-port> to /sock/proxy.sock = connect_proxy.py outside, which tunnels CONNECT to allowlisted host:port only.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN=""; SCAF=""; XCA=""; PORT=3128; ENVS=(); PASS=(); ROX=(); BR=()
while [ $# -gt 0 ]; do case "$1" in
  --run-dir) RUN="$2"; shift 2;; --scaffold) SCAF="$2"; shift 2;; --extra-ca) XCA="$2"; shift 2;; --env) ENVS+=("$2"); shift 2;; --pass) PASS+=("$2"); shift 2;; --ro-extra) ROX+=("$2"); shift 2;; --proxy-port) PORT="$2"; shift 2;; --bridge) BR+=("${2%%:*}" "/sock/${2#*:}"); shift 2;; --) shift; break;; *) echo "sandbox.sh: unknown arg $1" >&2; exit 64;; esac; done
[ -n "$RUN" ] && [ -n "$SCAF" ] && [ $# -gt 0 ] || { echo "usage: sandbox.sh --run-dir D --scaffold claude|hermes [--env K=V] -- cmd..." >&2; exit 64; }
case "$RUN" in /dev/shm/wsp_hermes/*) ;; *) echo "sandbox.sh: run dir must be under /dev/shm/wsp_hermes/" >&2; exit 64;; esac
HA="${HERMES_AGENT:-/home/darkstar/.hermes/hermes-agent}"; UVPY="/home/darkstar/.local/share/uv/python"
[ -S "$RUN/sock/proxy.sock" ] || { echo "sandbox.sh: $RUN/sock/proxy.sock missing (start connect_proxy.py first)" >&2; exit 65; }
mkdir -p "$RUN/home" "$RUN/etc"
printf 'sandbox:x:1000:1000:sandbox:/home/sandbox:/bin/sh\n' > "$RUN/etc/passwd"; printf 'sandbox:x:1000:\n' > "$RUN/etc/group"
B=(bwrap --unshare-all --die-with-parent --new-session --clearenv --hostname sandbox
   --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin --symlink usr/sbin /sbin
   --ro-bind /etc/ssl /etc/ssl --ro-bind /etc/ca-certificates /etc/ca-certificates --ro-bind "$RUN/etc/passwd" /etc/passwd --ro-bind "$RUN/etc/group" /etc/group
   --proc /proc --dev /dev --tmpfs /tmp --tmpfs /home --dir /home/sandbox --bind "$RUN/home" /home/sandbox
   --ro-bind "$RUN/sock" /sock --ro-bind "$HERE/mcp_shim.py" /opt/wsp/mcp_shim.py --ro-bind "$HERE/tcp_bridge.py" /opt/wsp/tcp_bridge.py
   # the venv Python (has the 'mcp' package for the shim) lives at its real path; its interpreter is the uv-managed 3.11.15
   --ro-bind "$UVPY/cpython-3.11.15-linux-x86_64-gnu" "$UVPY/cpython-3.11.15-linux-x86_64-gnu" --symlink cpython-3.11.15-linux-x86_64-gnu "$UVPY/cpython-3.11-linux-x86_64-gnu")
case "$SCAF" in
  hermes) B+=(--ro-bind "$HA" "$HA" --ro-bind "$HERE/vendor" /opt/wsp/pylib);;                                   # whole code tree, read-only (the venv points into it)
  claude) B+=(--ro-bind "$HA/venv" "$HA/venv")                           # only the venv for the shim
          CB="${CLAUDE_BIN:-$(readlink -f "$(command -v claude)")}"; B+=(--ro-bind "$CB" /opt/claude/claude);;
  *) echo "sandbox.sh: --scaffold claude|hermes" >&2; exit 64;; esac
if [ -n "$XCA" ]; then   # tests only: the stub's self-signed cert added to the system bundle, seen at the usual path
  cat /etc/ssl/certs/ca-certificates.crt "$XCA" > "$RUN/ca-bundle.crt"; B+=(--ro-bind "$RUN/ca-bundle.crt" /etc/ssl/certs/ca-certificates.crt --ro-bind "$XCA" /opt/wsp/extra-ca.pem)
  B+=(--setenv NODE_EXTRA_CA_CERTS /opt/wsp/extra-ca.pem --setenv SSL_CERT_FILE /etc/ssl/certs/ca-certificates.crt --setenv REQUESTS_CA_BUNDLE /etc/ssl/certs/ca-certificates.crt); fi
for x in "${ROX[@]:-}"; do [ -n "$x" ] && B+=(--ro-bind "${x%%:*}" "${x#*:}"); done   # --ro-extra HOSTPATH:SANDBOXPATH (read-only), used to keep Hermes from seeding skills
PX="http://127.0.0.1:$PORT"
B+=(--setenv HOME /home/sandbox --setenv USER sandbox --setenv LOGNAME sandbox --setenv SHELL /bin/sh --setenv PATH /usr/bin:/bin --setenv LANG C.UTF-8 --setenv TMPDIR /tmp --setenv WSP_SOCKET /sock/wsp.sock
    --setenv HTTP_PROXY "$PX" --setenv HTTPS_PROXY "$PX" --setenv http_proxy "$PX" --setenv https_proxy "$PX" --setenv NO_PROXY 127.0.0.1,localhost --setenv no_proxy 127.0.0.1,localhost
    --setenv PYTHONDONTWRITEBYTECODE 1 --chdir /home/sandbox)
for kv in "${ENVS[@]:-}"; do [ -n "$kv" ] && B+=(--setenv "${kv%%=*}" "${kv#*=}"); done
for n in "${PASS[@]:-}"; do [ -n "$n" ] && B+=(--setenv "$n" "${!n-}"); done   # --pass NAME: value comes from this process's environment
# bwrap reads its whole argument list from fd 3 (--args), so neither --env values nor --pass secrets (only the command and its arguments are on bwrap's own command line) ever appear in a process listing
exec 3< <(printf '%s\0' "${B[@]:1}")
exec bwrap --args 3 /usr/bin/python3 /opt/wsp/tcp_bridge.py "$PORT" /sock/proxy.sock "${BR[@]}" -- "$@"
