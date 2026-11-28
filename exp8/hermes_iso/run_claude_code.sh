#!/bin/bash
# Scaffold A: Claude Code (claude -p, stream-json) inside sandbox.sh, talking to a non-Anthropic model through an Anthropic-compatible URL.
#   ANTHROPIC_BASE_URL=... ANTHROPIC_AUTH_TOKEN=... run_claude_code.sh --run-dir D --model M --prompt-file F (--new SID | --resume SID)
#        [--system-prompt-file F | --default-system-prompt] [--effort E] [--extra-ca PEM] [--max-thinking N] [--bare-env K=V]... [--bridge PORT:SOCK]
# The prompt is read by claude from stdin (never on a command line). stdout = the stream-json events; the driver redirects it. The session transcript
# stays in <run-dir>/home/.claude/projects/ (private HOME) and is archived by the driver. Secrets reach the sandbox by environment only (sandbox.sh --pass).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN=""; MODEL=""; PF=""; SID=""; MODE=""; SPF=""; EFFORT=""; XCA=""; DEFSP=0; THINK=""; MAXOUT=131072; SIMPLE=1; EXTRA=()
while [ $# -gt 0 ]; do case "$1" in
  --run-dir) RUN="$2"; shift 2;; --model) MODEL="$2"; shift 2;; --prompt-file) PF="$2"; shift 2;; --new) MODE=new; SID="$2"; shift 2;; --resume) MODE=resume; SID="$2"; shift 2;;
  --system-prompt-file) SPF="$2"; shift 2;; --default-system-prompt) DEFSP=1; shift;; --effort) EFFORT="$2"; shift 2;; --extra-ca) XCA="$2"; shift 2;; --max-thinking) THINK="$2"; shift 2;; --max-output) MAXOUT="$2"; shift 2;; --no-simple) SIMPLE=0; shift;; --env) EXTRA+=(--env "$2"); shift 2;; --bridge) EXTRA+=(--bridge "$2"); shift 2;;
  *) echo "run_claude_code.sh: unknown arg $1" >&2; exit 64;; esac; done
[ -n "$RUN" ] && [ -n "$MODEL" ] && [ -f "$PF" ] && [ -n "$SID" ] || { echo "usage: see header" >&2; exit 64; }
: "${ANTHROPIC_BASE_URL:?}"; : "${ANTHROPIC_AUTH_TOKEN:?}"
mkdir -p "$RUN/home"
cat > "$RUN/home/mcp.json" <<J
{"mcpServers": {"wsp": {"command": "/home/darkstar/.hermes/hermes-agent/venv/bin/python", "args": ["/opt/wsp/mcp_shim.py", "--socket", "/sock/wsp.sock"], "env": {"WSP_SOCKET": "/sock/wsp.sock", "PYTHONDONTWRITEBYTECODE": "1"}}}}
J
SP=()
if [ "$DEFSP" = 0 ]; then [ -n "$SPF" ] || SPF="$HERE/system_prompt.txt"; SP=(--system-prompt "$(cat "$SPF")"); fi   # default: the old harness's one line ("Answer the user's request.")
# every built-in tool off: --tools "" removes them; --disallowedTools repeats the names so a tool added by a later version stays refused
DENY="Bash,BashOutput,KillShell,Read,Write,Edit,MultiEdit,Glob,Grep,LS,WebSearch,WebFetch,Task,Agent,TodoWrite,NotebookEdit,NotebookRead,Skill,SlashCommand,ExitPlanMode,EnterPlanMode,AskUserQuestion,ToolSearch,Monitor,PowerShell,Workflow,CronCreate,CronDelete,CronList,EnterWorktree,ExitWorktree,SendMessage,TaskStop,TaskOutput"
ALLOW="mcp__wsp__run_python mcp__wsp__forward_pass mcp__wsp__submit_final"
SESS=(--session-id "$SID"); [ "$MODE" = resume ] && SESS=(--resume "$SID")
CMD=(/opt/claude/claude -p --model "$MODEL" --output-format stream-json --verbose --mcp-config /home/sandbox/mcp.json --strict-mcp-config
     --tools "" --disallowedTools "$DENY" --allowedTools $ALLOW --permission-mode dontAsk --setting-sources "" --disable-slash-commands --no-chrome "${SP[@]}" "${SESS[@]}")
[ -n "$EFFORT" ] && CMD+=(--effort "$EFFORT")
export ANTHROPIC_MODEL="$MODEL"
ENVS=(--env ANTHROPIC_DEFAULT_HAIKU_MODEL="$MODEL" --env ANTHROPIC_DEFAULT_SONNET_MODEL="$MODEL" --env ANTHROPIC_DEFAULT_OPUS_MODEL="$MODEL" --env ANTHROPIC_SMALL_FAST_MODEL="$MODEL" --env CLAUDE_CODE_SUBAGENT_MODEL="$MODEL"
      --env CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 --env DISABLE_TELEMETRY=1 --env DISABLE_ERROR_REPORTING=1 --env DISABLE_AUTOUPDATER=1 --env DISABLE_BUG_COMMAND=1 --env DISABLE_GROWTHBOOK=1
      --env CLAUDE_CODE_DISABLE_AUTO_MEMORY=1 --env CLAUDE_CODE_DISABLE_CLAUDE_MDS=1 --env CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1 --env CLAUDE_CODE_DISABLE_FILE_CHECKPOINTING=1 --env CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS=1
      --env CLAUDE_CODE_DISABLE_FAST_MODE=1 --env CLAUDE_CODE_DISABLE_CRON=1 --env DISABLE_AUTO_COMPACT=1 --env DISABLE_COMPACT=1 --env DISABLE_COST_WARNINGS=1
      --env ENABLE_TOOL_SEARCH=false --env CLAUDE_CODE_MAX_OUTPUT_TOKENS="$MAXOUT" --env MCP_TOOL_TIMEOUT=86400000 --env MCP_TIMEOUT=120000 --env API_TIMEOUT_MS=3000000 --env CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT=0 --env ANTHROPIC_BASE_URL="$ANTHROPIC_BASE_URL")
# ENABLE_TOOL_SEARCH=false: otherwise a 4th "DeferredToolPlaceholder" tool (defer_loading) is sent. CLAUDE_CODE_SIMPLE=1 (what --bare sets): drops hooks/plugins sync/auto-memory/CLAUDE.md discovery
# AND the injected "# Environment" block (cwd, OS version, shell, curl advice). MAX_OUTPUT: no per-turn cap of ours (plan 5.1); default of Claude Code is 32,000.
[ "$SIMPLE" = 1 ] && ENVS+=(--env CLAUDE_CODE_SIMPLE=1)
[ -n "$THINK" ] && ENVS+=(--env MAX_THINKING_TOKENS="$THINK")
XC=(); [ -n "$XCA" ] && XC=(--extra-ca "$XCA")
exec "$HERE/sandbox.sh" --run-dir "$RUN" --scaffold claude "${XC[@]}" --pass ANTHROPIC_AUTH_TOKEN --pass ANTHROPIC_MODEL "${ENVS[@]}" "${EXTRA[@]}" -- "${CMD[@]}" < "$PF"
