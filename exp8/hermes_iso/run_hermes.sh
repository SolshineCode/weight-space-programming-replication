#!/bin/bash
# Scaffold B: Hermes Agent inside sandbox.sh with a PRIVATE HERMES_HOME (<run-dir>/home/hermes_home, in /dev/shm). Plan section 4. Never uses `hermes profile create`,
# never reads or writes ~/.hermes (the sandbox does not even contain it, apart from the read-only code tree).
#   WSP_MODEL_API_KEY=... run_hermes.sh --run-dir D --model M --prompt-file F [--resume SESSION_ID] [--provider custom|openrouter|zai] [--base-url URL] [--effort E] [--only-provider z-ai] [--extra-ca PEM]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN=""; MODEL=""; PF=""; RESUME=""; PROV=custom; BASE=""; EFFORT=max; ONLY=""; XCA=""; EXTRA=()
while [ $# -gt 0 ]; do case "$1" in
  --run-dir) RUN="$2"; shift 2;; --model) MODEL="$2"; shift 2;; --prompt-file) PF="$2"; shift 2;; --resume) RESUME="$2"; shift 2;; --provider) PROV="$2"; shift 2;; --base-url) BASE="$2"; shift 2;;
  --effort) EFFORT="$2"; shift 2;; --only-provider) ONLY="$2"; shift 2;; --extra-ca) XCA="$2"; shift 2;; --env) EXTRA+=(--env "$2"); shift 2;; *) echo "run_hermes.sh: unknown arg $1" >&2; exit 64;; esac; done
[ -n "$RUN" ] && [ -n "$MODEL" ] && [ -f "$PF" ] || { echo "usage: see header" >&2; exit 64; }
: "${WSP_MODEL_API_KEY:?}"
HH="$RUN/home/hermes_home"; mkdir -p "$HH"
BL=""; [ -n "$BASE" ] && BL="  base_url: $BASE"
RT=""; [ -n "$ONLY" ] && RT="provider_routing:
  only: [\"$ONLY\"]                 # hard whitelist (OpenRouter)
  require_parameters: true"
sed -e "s|__PROVIDER__|$PROV|" -e "s|__MODEL__|$MODEL|" -e "s|__EFFORT__|$EFFORT|" -e "s|__KEY_ENV_LINE__|  key_env: WSP_MODEL_API_KEY|" "$HERE/config.yaml" | python3 -c "
import sys; t=sys.stdin.read(); t=t.replace('__BASE_URL_LINE__', sys.argv[1]).replace('__PROVIDER_ROUTING__', sys.argv[2]); sys.stdout.write('\n'.join(l for l in t.split('\n') if l.strip()!='' ) + '\n')" "$BL" "$RT" > "$HH/config.yaml"
cp "$HERE/SOUL.md" "$HH/SOUL.md"; touch "$HH/.no-bundled-skills"; mkdir -p "$HH/skills"   # skills/ is bound read-only (empty) below: the marker alone still lets Hermes seed an "essential" skill
cp "$PF" "$RUN/home/first_message.txt"
Q=(--query-file /home/sandbox/first_message.txt); [ -n "$RESUME" ] && Q+=(--resume "$RESUME")
CMD=(/home/darkstar/.hermes/hermes-agent/venv/bin/python -m hermes_cli.main chat -Q --format stream-json --reasoning "$EFFORT" "${Q[@]}")
ENVS=(--env HERMES_HOME=/home/sandbox/hermes_home --env HERMES_DUMP_REQUESTS=true --env PYTHONPATH=/home/darkstar/.hermes/hermes-agent:/opt/wsp/pylib --env NO_COLOR=1)
XC=(); [ -n "$XCA" ] && XC=(--extra-ca "$XCA")
cd /tmp   # nothing relative: the sandbox has its own cwd
exec "$HERE/sandbox.sh" --run-dir "$RUN" --scaffold hermes "${XC[@]}" --pass WSP_MODEL_API_KEY --ro-extra "$HH/skills:/home/sandbox/hermes_home/skills" "${ENVS[@]}" "${EXTRA[@]}" -- "${CMD[@]}"
