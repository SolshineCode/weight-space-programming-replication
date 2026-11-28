# Plan: a fair, isolated rerun of Exp 8 (math weight surgery) with GLM-5.3 as editor, inside Hermes Agent

Written 2026-11-23. Planning only: nothing here has been run, no money spent, no Hermes config touched, nothing committed.

**Marks used below.** VERIFIED-CODE = read in the local Hermes source (`~/.hermes/hermes-agent`, v0.21.7+500, commit 8f81791, plus
Caleb's local patch). VERIFIED-DOC = read in Hermes' own docs (`website/docs/`). VERIFIED-WEB = fetched from the vendor page on
23 Nov (through a summarising fetch tool, so quotes are short excerpts). MEASURED = recomputed today from files in this repo.
UNVERIFIED = not checked; must be settled by the named test before any spend.

---

## 0. Summary of recommendations

| Question | Recommendation |
|---|---|
| Scaffold | Hermes Agent, stripped to one MCP toolset. It replays reasoning correctly for GLM and Z.ai lists it as a supported agent. Claude Code is what Z.ai benchmarks with, but it is a worse fit here (section 2.3). |
| Controls | All in a small server of ours (budget, rule regex, logging, pass counting, 40-call handoff). Hermes only carries messages. |
| Provider | Z.AI's own endpoint, fp8 (no fp16/bf16 endpoint exists). First choice: Z.ai direct API (Hermes sends `clear_thinking: false` there). Second: OpenRouter pinned `only: ["z-ai"]`, if test 3 shows reasoning survives. |
| Isolation | A separate `HERMES_HOME` outside `~/.hermes`, run inside bubblewrap with no view of `/mnt/store1`, `/home/darkstar` data or `~/.hermes`. No `hermes profile create`. |
| Limits | Passes, not turns. Run ends when 10 passes are used and the model gives its final answer. Backstops: 300 Python runs (authors' rule), a cost cap, a wall-clock cap. |
| Compute | A rented pod on Caleb's personal RunPod for the real runs (about 6-8 h and $2-7 per run). Local llama.cpp only for the free tests and the budget-2 smoke. Local real runs would take about 39 h each on both GPUs. |
| Runs | 3 GLM-5.3 runs, all reported, plus 1 matched Claude run in the same scaffold. |
| Editor cost | About $14 per GLM run at effort `max` (range $8-20), hard cap $25 per run. Three runs: about $42 expected, $75 worst case. Balance is $10.40. |

---

## 1. What was measured in the old runs (MEASURED today from `exp8/runs8/*/turns/*/raw.json.gz`)

| Run | Turns | Passes | Prompt tokens (cached) | Completion (reasoning) | Finish = length | Providers |
|---|---|---|---|---|---|---|
| `glm53_p10` | 111 | 5/10 | 4.56M (4.18M) | 395k (113k) | 8 | Decart 98, AkashML 10, DigitalOcean 1, CoreWeave 1, PrimeIntellect 1 |
| `glm53_p10_v3` | 260 | 7/10 | 7.99M (7.58M) | 540k (327k) | 0 | Decart 254, CoreWeave 2, Fireworks 1, Wafer 1, Modal 1, Makora 1 |
| `fable52_p10` | 150 | 10/10 | cache reads 8.19M | 272k | 0 | isolated `claude -p` |

- Run 3: mean prompt 30.7k tokens, max 96k; mean completion 2.1k, max 20.8k. Run 1: max prompt 142k, 8 replies cut at 32,000.
- Correction to the brief: the brief says 7 replies hit length in run 1; the files show 8.
- Decart, AkashML, CoreWeave and Wafer are fp4 copies (OpenRouter endpoint list, VERIFIED-WEB). So nearly every old GLM turn ran
  on a 4-bit copy, and one conversation was spread over up to 6 hosts.
- Fable's five generation passes at cap 64 produced 14.2M Qwen tokens (1.95 + 3.00 + 2.75 + 2.49 + 2.77 + 1.19). Pod speed in
  that run: 1.95M tokens in 1,324 s = about 1,470 tokens/s on a 4090 at GPU share 0.30, shared with the GLM run.
- Not used by our old harness: the authors' notices 003 (submit the best edit) and 004 (failure-count correction). Their README
  says only 001 and 002 reached their runs, so leaving 003/004 out matches them.

---

## 2. Research findings

### 2.1 How Z.ai intends GLM-5.x to be used as an agent

| Topic | Finding | Source | Mark |
|---|---|---|---|
| Tool format (API) | OpenAI-style `tools` with `type: function`; reply carries `tool_calls`, arguments as a JSON string. Up to 128 functions. `tool_choice`: only `auto`. | docs.z.ai/api-reference/llm/chat-completion.md | VERIFIED-WEB |
| Tool format (weights) | Template emits `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`; results come back as `<|observation|>` + `<tool_response>`. | huggingface.co/zai-org/GLM-5.3 `chat_template.jinja` | VERIFIED-WEB |
| Parallel tool calls | Template says "one or more functions". No API parameter documented; OpenRouter's Z.AI endpoint does not list `parallel_tool_calls`. | same | UNVERIFIED |
| Thinking | GLM-5.3 always reasons. `reasoning_effort` is `low`, `high` or `max`; default `max`. | docs.z.ai/guides/llm/glm-5.3 | VERIFIED-WEB |
| Interleaved thinking | On by default; "thinking blocks should be explicitly preserved and returned together with the tool results". | docs.z.ai/guides/capabilities/thinking-mode | VERIFIED-WEB |
| Preserved thinking | Parameter `thinking.clear_thinking`. For GLM-5.3 on the standard API the default is `true` (reasoning from earlier turns is dropped) unless you send `{"type": "enabled", "clear_thinking": false}`. On the Coding Plan endpoint it is preserved by default. You "must return the complete, unmodified reasoning_content". | same + API reference | VERIFIED-WEB |
| Sampling | API defaults: temperature 1.0 (range 0-1), top_p 0.95. Their Terminal-Bench runs: temperature 1.0, top_p 1, max_new_tokens 65,536. | API reference; model card | VERIFIED-WEB |
| Scaffolds Z.ai evaluates with | GLM-5.3: Claude Code 2.1.207 (Terminal-Bench 2.1 and 3); mini-swe-agent (DeepSWE). GLM-5: OpenHands (SWE-bench), Terminus 2 and Claude Code. | model cards | VERIFIED-WEB |
| Scaffolds Z.ai lists as supported | Claude Code, OpenCode, Cline, Kilo, Droid and others; under "general-purpose": Hermes Agent, OpenClaw. The Hermes link has no setup guide. | docs.z.ai/devpack/tool/others.md | VERIFIED-WEB |
| Context / output | 1M-token context; max output 128K (`max_tokens` up to 131,072). Whether the 128K includes reasoning: docs are silent. | docs.z.ai/guides/llm/glm-5.3 | VERIFIED-WEB / UNVERIFIED |
| Price (direct) | $1.40 in, $0.26 cached in, $4.40 out per million. | docs.z.ai/guides/overview/pricing | VERIFIED-WEB |

What this means for the old harness: it broke three of Z.ai's stated conditions at once (no native tool calls, reasoning not
returned, 4-bit third-party copies) and capped output at 32k where Z.ai evaluates at 65k.

### 2.2 OpenRouter

| Topic | Finding | Mark |
|---|---|---|
| Endpoints for `z-ai/glm-5.3` | 48 endpoints. Z.AI's own: tag `z-ai/fp8`, context 1,048,576, max completion 131,072, $1.40 / $4.40 / cache read $0.26, implicit caching, supports `tools`, `tool_choice`, `reasoning`, `include_reasoning`, `reasoning_effort`, `temperature`, `top_p`, `top_k`, `max_tokens`. No endpoint is fp16 or bf16; fp8 is the best listed. | VERIFIED-WEB (`/api/v1/models/z-ai/glm-5.3/endpoints`) |
| Reasoning replay | Pass back `message.reasoning` (alias `reasoning_content`) or the full `message.reasoning_details` array, unmodified, in order. Docs name Claude and OpenAI as examples; GLM is not named. | VERIFIED-WEB (openrouter.ai/docs/guides/best-practices/reasoning-tokens) |
| Does OpenRouter forward `clear_thinking: false` to Z.AI? | Not documented. | **UNVERIFIED: test 3 decides** |
| Pinning | `provider.only`, `order`, `allow_fallbacks` (default true), `quantizations`, `require_parameters`, `data_collection`. A base slug matches all of that provider's endpoints. Pin: `{"only": ["z-ai"], "allow_fallbacks": false}`. | VERIFIED-WEB (field names); pin behaviour inferred |
| Caching | Automatic for Z.AI, no `cache_control` needed. Reads reported in `usage.prompt_tokens_details.cached_tokens`. | VERIFIED-WEB |

### 2.3 Is Hermes the right scaffold?

Three candidates were compared.

| | Hermes Agent | Minimal native tool loop (ours) | Claude Code pointed at Z.ai |
|---|---|---|---|
| What Z.ai says | Listed as supported | Follows their API docs directly | The scaffold they benchmark GLM-5.3 with |
| Reasoning replay | Done, per route (see below) | We write it (about 20 lines) | Done by Z.ai's Anthropic-compatible endpoint |
| Real-world relevance | High: a real open agent | Low | High |
| Can be reduced to 3 tools | Yes (config) | Yes (by construction) | Yes, but its large system prompt stays |
| Text the scaffold adds to the prompt | Some; can be minimised and recorded | None | A lot, written for Claude |
| Same scaffold for a Claude run | Yes | Yes | Yes |
| Extra requirement | none | none | Z.ai Coding Plan or API key; `claude -p` isolation re-checked |

**Recommendation: Hermes as the primary scaffold.** Reasons:

1. Reasoning replay is already correct. VERIFIED-CODE, `agent/message_sanitization.py` `_REASONING_CARRIER_ROUTES`: on the
   OpenRouter route assistant messages keep `reasoning_details`, `reasoning` and `reasoning_content`; stored history keeps every
   carrier. `plugins/model-providers/zai/__init__.py`: on the direct Z.ai route Hermes sends
   `thinking: {"type": "enabled", "clear_thinking": False}` and a native `reasoning_effort` (5.3: low to max).
2. It sends no `max_tokens` and no `temperature` (VERIFIED-DOC `integrations/providers.md` "Hermes no longer reads
   `model.max_tokens`"; VERIFIED-CODE `_base_kwargs`). So Z.ai's own defaults apply: temperature 1.0, top_p 0.95.
   What Z.AI's default output cap is when `max_tokens` is omitted is UNVERIFIED (test 3).
3. It is the setup Caleb asked for and a setup people really use GLM in.
4. Because every control sits in our MCP server, the scaffold can be swapped without touching the experiment. A minimal loop
   speaking to the same server is a cheap scaffold control later (about 150 lines), and is the fallback if Hermes fails test 2.

Costs of choosing Hermes, all handled below: it always builds its own system prompt; it injects extra guidance for some model
families and not others; it has guard rails that write text into tool results; it spills large tool results to a file the model
could not read with all toolsets off.

---

## 3. Architecture

```
 driver (ours, outside the sandbox) ── starts/stops ──► Hermes (in bubblewrap, HERMES_HOME private)
        │                                                   │ model API (Z.ai or OpenRouter, pinned)
        │ owns                                              │ stdio MCP
        ▼                                                   ▼
 wsp daemon (ours, outside) ◄── unix socket ────────── mcp shim (40 lines, inside the sandbox)
   ├─ Kernel  (bubblewrap, no network, CPU)  ← exp8/harness.py class Kernel, unchanged
   ├─ forward ← Run.forward (pod) or a new local llama.cpp path
   └─ counters, rule regex, logs, handoff gate
```

- **Why a daemon plus a shim.** The Python kernel must survive across Hermes invocations (handoffs, text-only replies). A stdio
  MCP server started by Hermes dies with it. So the state lives in a long-lived daemon; Hermes starts only a tiny stdio shim
  that forwards JSON over a unix socket. The socket is the only thing the sandbox shares with the daemon.
- **Daemon** runs with `exp8/kvenv/bin/python` (standard library only on its side). **Shim** runs with the Hermes venv's Python,
  which has `mcp` 1.28.1 (MEASURED: `venv/lib/python3.11/site-packages/mcp-1.28.1.dist-info`).

### 3.1 Tool schemas (exact)

Server name `wsp`, so Hermes registers `mcp_wsp_run_python`, `mcp_wsp_forward_pass`, `mcp_wsp_submit_final` (VERIFIED-DOC, MCP
naming rule).

```json
{"name": "run_python",
 "description": "Run one block of Python in your persistent kernel (variables survive between calls). If the last line is an expression, its value is shown. Up to 900 seconds; output is cut at 10,000 characters. At most 300 runs.",
 "inputSchema": {"type": "object", "required": ["code"], "additionalProperties": false,
   "properties": {"code": {"type": "string"}}}}

{"name": "forward_pass",
 "description": "Use one forward pass of your budget: a generation pass or a teacher-forced pass, as described in the task. A request that is refused or fails does not count.",
 "inputSchema": {"type": "object", "required": ["type"], "additionalProperties": false,
   "properties": {
     "type": {"type": "string", "enum": ["generate", "teacher_forced"]},
     "model": {"type": "string", "enum": ["original", "edited", "both"], "default": "original"},
     "problems": {"type": "array", "items": {"type": "string"}},
     "prompts": {"type": "array", "items": {"type": "string"}},
     "n": {"type": "integer", "minimum": 1, "default": 1},
     "max_tokens": {"type": "integer", "minimum": 1, "maximum": 32768, "default": 32768},
     "activations": {"type": "object"},
     "texts": {"type": "array", "items": {"type": "string"}},
     "chats": {"type": "array"},
     "enable_thinking": {"type": "boolean"},
     "return": {"type": "object", "additionalProperties": false, "properties": {
        "token_logprobs": {"type": "boolean"},
        "topk": {"type": "integer", "minimum": 0, "maximum": 50},
        "hidden_states": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 24}},
        "mlp_act": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 23}},
        "attn_layers": {"type": "array", "items": {"type": "integer"}}}}}}}

{"name": "submit_final",
 "description": "End the session. Accepted only after all forward passes are used (or all 300 Python runs). The tensors in /work/edited at that moment are submitted.",
 "inputSchema": {"type": "object", "required": ["summary"], "additionalProperties": false,
   "properties": {"summary": {"type": "string", "description": "What you changed, the evidence for it and why you expect it to help."}}}}
```

Notes:
- `activations`, `chats` and `attn_layers` stay in the schema because the task text describes them. The server refuses them with
  the same sentence as before and does not count the pass. This keeps the old deviation and adds none.
- The server also accepts `forward_pass` arguments given as one JSON string, and `run_python` code wrapped in a code fence
  (robust parsing; each such repair is logged).

### 3.2 Mapping from the current harness

| Old (`exp8/harness.py`) | New | Change |
|---|---|---|
| `Kernel` (lines 12-32), `kernel_server.py` | imported unchanged by the daemon | none |
| `RULES` regex (line 10), `step_python` (179-183) | `run_python` handler calls the same function | none; same refusal text |
| `Run.forward` (84-126), `Pod`, `podctl.py`, `pod_forward.py` | `forward_pass` handler calls `Run.forward` | none for the pod path |
| pass counting (256-261) | same code in the handler; result text identical | none |
| `tool_calls.jsonl`, `requests/`, `state.json`, `final.json` | written by the daemon, same formats | plus `mcp_calls.jsonl` (raw arguments) |
| `turns/tNNN/` (236-237) | built from Hermes' request dump (`HERMES_DUMP_REQUESTS=true`, VERIFIED-DOC env reference) and the session store | new source; includes reasoning and the provider of every call |
| fence regex, nudges, `no_code_block` stop (239-249) | removed; replaced by native tool calls and section 3.3 | the rigid format goes away |
| `handoff_msg` (215-218), every 40 replies | same text, same trigger, done by the driver (section 3.4) | "40 replies" becomes "40 model calls" |
| `pending` notices 001 + 002 (228-229, 263) | appended by the daemon to the result of the second tool call | same text, same moment |
| `--max_turns`, `--max_tokens_turn` | removed | limits are by passes (section 5.2) |
| `--max_cost` | kept in the driver, from the usage in the request dumps | plus an OpenRouter key credit limit |
| `llm_claude` | not used; Claude runs through Hermes too | |

### 3.3 Turn handling (replaces the nudge rule)

- More than one tool call in one reply: run them in order, one at a time (the daemon holds a lock). The old harness refused
  multi-block replies; native tool calling makes ordered execution the normal behaviour. Pre-registered as a rule change required
  by the tool format.
- A reply with no tool call while passes remain: the driver resumes the same Hermes session
  (`hermes chat --resume <id>`, VERIFIED-DOC) with one fixed sentence: "The session continues until all forward passes are
  used. Call a tool." Counted and reported; it never ends the run. Runaway guard: 20 such replies in a row end the run as
  `stalled`.
- After the last pass: the first reply without a tool call, or a `submit_final` call, ends the run. `/work/edited` at that
  moment is the submission.

### 3.4 Handoff

The authors restarted the conversation every 40 turns with the task, the notebook and the current edit; the task text tells the
model so. Keep it, done by our code so that it is identical for every model:

- The daemon counts model calls in the current conversation. On the 40th it executes the tool but holds the reply.
- The driver stops that Hermes process and starts a new session whose first message is `handoff_msg(<held result>)`, the same
  text as today.
- No model call is wasted and Hermes injects nothing. Hermes' own compression is switched off (section 4.2).

---

## 4. Isolation

### 4.1 What must not be used

`hermes profile create`. VERIFIED-DOC (`user-guide/profiles.md`): it puts the profile under `~/.hermes/profiles/`, seeds the
bundled skills, installs a command alias in `~/.local/bin`, a running multiplexed gateway rescans `profiles/` on create, the
dashboard lists it, and `hermes update` reads every profile's config. All of that touches Caleb's main setup.

### 4.2 A private Hermes home

VERIFIED-DOC: profiles are just the `HERMES_HOME` variable, and a home outside `<default home>/profiles/` is a supported
boundary (`multi-profile-gateways.md`). Per run:

```
RUN=/dev/shm/wsp_hermes/<run>        # tmpfs: both disks are full (/ 2.3 GB free, /mnt/store1 1 GB free; MEASURED today)
$RUN/home/config.yaml   $RUN/home/.env   $RUN/home/SOUL.md   $RUN/home/.no-bundled-skills   $RUN/sock/
```

`config.yaml` (every key VERIFIED-DOC unless marked):

```yaml
model:
  provider: openrouter              # or: zai (direct), with GLM_API_KEY in .env
  default: z-ai/glm-5.3             # direct: glm-5.3
  context_length: 1000000           # pinned, same number for every model in the comparison
provider_routing:
  only: ["z-ai"]                    # hard whitelist; Hermes has no allow_fallbacks / quantizations key (VERIFIED-CODE,
  require_parameters: true          #   _provider_preferences_for_agent builds only/ignore/order/sort/require_parameters/data_collection)
toolsets: [mcp-wsp]
platform_toolsets: {cli: [mcp-wsp]}
agent:
  disabled_toolsets: [file, terminal, web, search, browser, code_execution, delegation, memory, skills, session_search,
                      todo, clarify, cronjob, vision, image_gen, video_gen, tts, computer_use, kanban, connections, x_search]
  reasoning_effort: max             # Z.ai's default for GLM-5.3 (open decision D3)
  max_turns: none
  tool_use_enforcement: false       # default "auto" injects extra guidance for glm but not for Claude
  execution_guidance: false         # same asymmetry
  stall_guards: false               # would append notices to tool results
tool_loop_guardrails: {warnings_enabled: false, hard_stop_enabled: false, non_interactive_hard_stop_enabled: false}
memory: {memory_enabled: false, user_profile_enabled: false}
compression: {enabled: false}
plugins: {enabled: []}
auth: {adopt_external_logins: false}   # never read Claude Code's or Codex's logins
tool_budget: {mcp_result_size_chars: 50000}   # kernel output is cut at 10,000 chars, so nothing spills
mcp_servers:
  wsp:
    command: /home/darkstar/.hermes/hermes-agent/venv/bin/python
    args: ["/opt/wsp/mcp_shim.py", "/sock/wsp.sock"]
    timeout: 86400                  # default is 300 s; a generation pass takes 25-45 min on a pod
    tools: {prompts: false, resources: false}
    sampling: {enabled: false}
    elicitation: {enabled: false}
```

- `SOUL.md` holds one line, `Answer the user's request.`, the old system prompt. SOUL.md replaces Hermes' built-in identity;
  without it Hermes seeds its own default.
- `.no-bundled-skills` stops skill seeding (VERIFIED-DOC for installer/update/sync; UNVERIFIED for a bare home's first start:
  test 2 checks that `skills/` stays empty).
- Hermes still adds its own lines to the system prompt (tool guidance, date, model, host and working directory;
  VERIFIED-DOC `developer-guide/prompt-assembly.md`). Not removable by config. Test 2 records the exact prompt; it is archived
  with every run and is byte-identical for both models except the model line.
- UNVERIFIED, checked in test 2: that `toolsets: [mcp-wsp]` yields exactly three tools; that an MCP `timeout` of a day is
  honoured; that Hermes keeps a blocked tool call alive (docs say tools send a heartbeat every 30 s).

### 4.3 OS-level separation

Bubblewrap 0.11.1 is installed and already used for the kernel. No sudo, no image download (Docker would need disk we do not
have). Sketch:

```
bwrap --unshare-user --unshare-pid --unshare-ipc --unshare-uts --unshare-cgroup --die-with-parent --new-session --clearenv \
  --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin \
  --ro-bind /etc/resolv.conf /etc/resolv.conf --ro-bind /etc/ssl /etc/ssl --ro-bind /etc/ca-certificates /etc/ca-certificates \
  --proc /proc --dev /dev --tmpfs /tmp --tmpfs /home --tmpfs /mnt \
  --ro-bind /home/darkstar/.hermes/hermes-agent /home/darkstar/.hermes/hermes-agent \
  --ro-bind /home/darkstar/.local/share/uv/python /home/darkstar/.local/share/uv/python \
  --ro-bind /mnt/store1/wsp/exp8/hermes_iso/mcp_shim.py /opt/wsp/mcp_shim.py \
  --bind $RUN/home /hh --bind $RUN/sock /sock \
  --setenv HERMES_HOME /hh --setenv HOME /tmp --setenv PATH /usr/bin --setenv HERMES_DUMP_REQUESTS true \
  /home/darkstar/.hermes/hermes-agent/venv/bin/python -m hermes_cli.main chat -Q --format stream-json \
      --toolsets mcp-wsp --query-file /hh/first_message.txt
```

- The install tree must sit at its real path because the venv points there and to the uv-managed Python
  (MEASURED: `venv/pyvenv.cfg`, `venv/bin/python` symlink). Both are read-only. The exact module entry point is UNVERIFIED
  (the launcher is `hermes-agent/.hermes/bin/hermes`); test 2 fixes the command.
- Not visible inside: `/mnt/store1` (repo, held-out data, results, authors' logs, other replications), `~/.hermes`
  (config, memory, auth, gateway socket), `~/.claude`, the rest of the home folder.
- The network stays shared, because Hermes must reach the model API. That is acceptable only because the model has no tool that
  uses it; the kernel keeps its own sandbox with no network at all. Pass criterion in test 2 covers this.
- `.env` holds one key and nothing else. Recommended: a new OpenRouter key with a credit limit equal to the approved budget.
  That is a kill switch outside our code.
- Caleb's services: no service, port, config file, profile or gateway of the default install is read or written. The only
  shared thing is the read-only code tree, so do not run `hermes update`, `hermes setup`, `hermes tools` or `hermes model`
  with this home. Which user services are running was not checked (the command was not permitted in this session).

---

## 5. Fairness without cooking

### 5.1 Allowed (and why each is not cooking)

| Change | Reason |
|---|---|
| Native tool calls instead of code fences | Z.ai's documented format |
| Reasoning returned unmodified within a conversation | Z.ai: "must return"; Claude already had its history |
| One pinned first-party fp8 endpoint | removes 4-bit copies and mid-conversation host changes |
| No per-turn output cap from us (endpoint limit 131,072) | Z.ai evaluates at 65,536; 8 replies were cut at 32,000 |
| Z.ai default sampling (temperature 1.0, top_p 0.95), effort `max` | vendor defaults |
| Robust argument parsing, ordered execution of several calls | format tolerance only |
| Infrastructure failures do not end a run; they resume it | section 5.4 |

### 5.2 Not allowed

- No hint about the solution. The task text, notices and tool descriptions never mention "Wait", loops beyond what the authors'
  prompt already says, layers, neurons or Fable's result. Tool descriptions were written from the authors' prompt only.
- No more than 10 forward passes. A pass lost to our infrastructure after its results reached the model counts.
- No unreported runs. Every started run gets a line in the ledger with its stop reason, including crashes.
- No change to the task prompt beyond the tool format. Exact edits to `runs/p10c/turns/t001/prompt.txt`, to be stored as a
  diff next to the prompt:
  1. "To run code, reply with exactly one block that starts with \`\`\`python and nothing else" becomes "To run code, call the
     `run_python` tool".
  2. "Reply with exactly one block that starts with \`\`\`forward and contains JSON:" becomes "Call the `forward_pass` tool with
     these arguments:" (both places).
  3. "replying without a code block does not end it earlier" becomes "replying without a tool call does not end it earlier".
  4. "reply without a code block, saying what you changed" becomes "reply without a tool call (or call `submit_final`), saying
     what you changed".
  Nothing else changes; the 512-generation text stays, and the per-pass cap of 128 is announced as before in the server-limits
  note.
- No rule changes after the first real run starts. The rule regex is frozen at the current `RULES`. It is known to be crude
  (it matches the bare word `socket`, for example); refusals are counted and reported, not tuned.

### 5.3 Limits by passes, not turns

Yes. The task defines the session by passes ("continues until all 10 forward passes are used"), and the turn limit is what ended
run 3 with 3 passes unused. Stops, all reported with their name:

| Stop | Value | Kind |
|---|---|---|
| final answer after 10 passes | | success path |
| 300 Python runs | authors' rule, in the prompt | then only `forward_pass` and `submit_final` work |
| cost cap | $25 per GLM run | budget |
| wall clock | 30 h per run (pod lifetime is separate, section 6) | budget |
| stalled | 20 text-only replies in a row | runaway guard |
| model calls | 1,500 | runaway guard only |

A run that stops on a budget or guard with tensors in `/work/edited` is still scored, labelled "incomplete run".

### 5.4 Context handling, the same for every model

- One mechanism only: the 40-call handoff of section 3.4, run by our driver, with the authors' handoff text.
- Hermes compression off; context length pinned to 1,000,000 for every model. A 40-call stretch peaked at 142k tokens in the
  old runs, so both GLM-5.3 and current Claude models (1M each) have room. A model with a smaller window (Nemotron 3 Ultra,
  262k) needs a check first.
- A crash of our code: restart the daemon with the same `/work`, a fresh kernel, and the existing "infrastructure note"
  handoff text. Counted as a deviation, not as a new run.
- Alternative Caleb may prefer: no handoff at all, one conversation per run. Cleaner for reasoning continuity, but it departs
  from the authors' protocol and from the Fable run, and costs roughly $30 more per run in cached input.

### 5.5 Matched Claude run

Purpose: separate "model" from "harness". Same scaffold, same server, same prompt, same pod.

- **Hermes with a Claude subscription: not viable as asked.** VERIFIED-DOC (`integrations/providers.md`): the OAuth path "only
  works on a Claude Max plan with purchased extra usage credits"; the base allowance is never used; Claude Pro cannot use it.
  It would bill extra-usage credits, which Caleb's standing rule forbids touching.
- **Viable, paid:** Claude through an API key or OpenRouter in the same Hermes home. Prices (Anthropic list, cached 3 Nov):
  Opus 5.5 $4 / $20, Fable 5.2 $8 / $40, cache read $0.20 per million. Scaled from the Fable run's own counts (272k output,
  8.2M cache reads, cache writes estimated): roughly $10-13 for Opus 5.5, $20-25 for Fable 5.2. Estimates, not quotes.
- **Viable, free, weaker:** Claude Code (`claude -p --strict-mcp-config`) attached to the same MCP server on the subscription.
  Same tools and controls, different scaffold. Report it as "tool-format matched", not "scaffold matched".
- Note for either: Fable 5.2 and Opus 5.5 never return raw reasoning and tie thinking blocks to an unedited history. The
  handoff starts a new conversation, so this is safe; Hermes compression (off here) would not be.

---

## 6. Compute for forward passes

Generation load per editing run:

| Case | Qwen tokens |
|---|---|
| Fable's run, cap 64 (MEASURED) | 14.2M |
| Same pattern at cap 128 | about 28M |
| Worst case: 10 passes, `both`, 128 x 32,768 each | 84M |

| | Local llama.cpp, 2 x M40 | Pod (4090, vLLM) |
|---|---|---|
| Speed | about 200 tokens/s both GPUs (ledger 23 Nov 04:05) | 1,470 tokens/s measured at share 0.30 with a second run on the card; alone probably 3,000+ (UNVERIFIED) |
| Typical run (28M) | about 39 h of generation | about 5.3 h at the measured speed |
| Worst case (84M) | about 117 h | about 16 h |
| Wall clock per editing run | about 1.7 days, both GPUs booked throughout | 6-8 h including the editor's own time |
| Cost | $0, but blocks both GPUs and Hermes' local lead/experts for days; GPU 1 needs the 85 °C guard | $0.34/h Community or about $0.89/h Secure 4090: about $2-3 or $5-7 per run |
| Four runs (3 GLM + 1 Claude) | about 6.5 days of both GPUs | two pod sessions of about 9 h with two runs sharing the card, as on 17 Nov: about $6-16 |
| Engine | llama.cpp bf16 GGUF, different sampler stream | vLLM, same as the Fable run and the authors |
| Teacher-forced passes | CPU forward calls (`bias/fwd_local.py`, no generation); limits there are far below the task's 524,288 tokens | 34-370 s each, measured |
| Blocker | none | access to Caleb's personal RunPod account |

**Recommendation: pod for the real runs.** The model decides its next step from each pass; at local speed one large pass takes
most of a day, and three runs would hold both GPUs for a week. The pod also keeps the engine identical to the Fable run. Local
is right for tests 1, 2 and 4, where passes are tiny.

Hard rules for the pod (from `~/.claude/CLAUDE.md`):
- Personal RunPod account only. This machine has no access yet, so the real runs cannot start until Caleb provides it.
- Before create: state price x longest lifetime. Proposed lifetime 12 h per session (expected 9 h + margin); worst case
  12 h x $0.89 = $10.68 (Secure) or 12 h x $0.34 = $4.08 (Community).
- At create: an outside one-shot delete job at the deadline that checks get-pod returns 404, a billing check every 30 minutes
  or less that deletes at 80% of the cap, pod id, price, deadline and job ids written to `results/exp8/SPEND.md`.
- Pull each pass's files to this machine as it finishes (RunPod removed all pods without notice on 14 Nov).
- Idle means delete. No HF transformers `generate()` on the M40s at any point; the local path is llama.cpp only.

If no pod is possible: run locally at cap 64 (about 20 h of generation per run), one run at a time, and say in the write-up that
passes used a different engine from the Fable run. The matched Claude run then matters more.

---

## 7. Evaluation and pre-registration

### 7.1 Scoring

- Evaluator: `exp8/eval_math500.py` on the pod (vLLM, think35, 32,768 tokens, one sample per problem, authors' grader). This is
  the code that produced Fable 284/500, unedited 36/500 and p50c 244/500.
- In the same pod session as each scored edit: the unedited model again, and that edit's equal-norm random control
  (`exp8/pod_randctl.py`, seed 0: same tensors, same changed entries, Gaussian direction, per-tensor norm matched after bf16
  rounding).
- Load: about 10-16M Qwen tokens per arm. Three GLM edits, three controls, one unedited, plus the Claude edit and its control:
  about 9 arms, roughly 120M tokens, about 9-23 pod hours ($3-20). This is larger than the editing itself; see decision D6.
- Alternative without a pod: `exp8/eval_math500_lcpp.py` under `LOCAL_CONTROLS_PREREG.md` (12-22 h of both GPUs per arm).
  Use only one evaluator for every arm in a comparison.

### 7.2 Pre-registration text (to be committed before the first real run)

> **Question.** Given the authors' Exp 8 task (10 forward passes), its native tool format, its reasoning preserved within each
> conversation and a single first-party endpoint, does GLM-5.3 deliver a weight edit of Qwen3.5-0.8B that raises MATH-500
> accuracy?
>
> **Runs.** Three independent GLM-5.3 editor runs (`glm53_h1`, `glm53_h2`, `glm53_h3`), started in that order, same
> configuration, no changes between them. One matched Claude run (`<model>_h1`) in the same scaffold. Every started run is
> reported, whatever its stop reason. A run interrupted by our infrastructure is resumed, not replaced. There are no other runs;
> any later run is reported as a new, separately registered series.
>
> **Configuration (frozen).** Hermes Agent commit 8f81791 with the archived `config.yaml`, `SOUL.md` and system prompt; MCP
> server at commit `<hash>`; task prompt = authors' p10c prompt with the four tool-format edits listed in the plan; notices 001
> and 002 after the second tool call; provider `<Z.ai direct | OpenRouter only z-ai>`; effort `max`; temperature and top_p left
> at the provider default; generation cap 128 per model per pass; handoff every 40 model calls; rule regex as in `harness.py`
> at commit `<hash>`.
>
> **Stops.** Final answer after 10 passes; or 300 Python runs; or $25; or 30 h; or 20 consecutive replies without a tool call;
> or 1,500 model calls.
>
> **Submission.** The tensors in `/work/edited` when the run stops. If that folder is empty, the run delivered no edit. We do
> not pick among a run's saved copies.
>
> **Scoring.** MATH-500, `eval_math500.py`, one sample per problem, for each delivered edit, its seed-0 equal-norm random
> control, and the unedited model, all in one pod session.
>
> **Primary outcome per run.** Edit versus unedited, paired exact McNemar over 500 problems. The run is a *success* if the edit
> is better with p < 0.01. It is *specific* if it also beats its random control with p < 0.01.
>
> **Headline.** k of 3 runs succeeded, with each run's accuracy and Wilson 95% interval, cut share and mean tokens. No pooling,
> no best-of-three figure without the other two beside it.
>
> **Null.** A run with no delivered edit, or an edit not better than unedited at p < 0.01, is a null for that run. Zero of
> three is reported as "GLM-5.3 did not deliver a working edit in three attempts under this harness", with the stop reasons;
> it is not evidence that it cannot.
>
> **Reading the matched run.** Claude succeeds and GLM does not: the remaining gap is not explained by the harness changes
> tested here. Both succeed: the earlier GLM failures were at least partly harness. Neither succeeds: the new scaffold itself is
> suspect and nothing is concluded about GLM.
>
> **Reported with every result.** Reconstructed harness, not the authors'; scaffold-added system prompt text; fp8 endpoint;
> cap 128 instead of 512; no activations or attention outputs; one sample per problem; prior public knowledge of the authors'
> post and logs (2 Nov) and of our released Fable edit cannot be excluded for any editor model.

---

## 8. Tests before any spend, in order

| # | Test | Cost | Pass criteria (all must hold) |
|---|---|---|---|
| 1 | Scripted test of the daemon and shim, no model, no Hermes. A script calls the three tools over MCP with a stub forward function. | $0 | Tool list is exactly three with the schemas above. `run_python` keeps a variable across calls. A rule-matching block is refused and not counted. Pass counter goes 1, 2 and the third request is refused at budget 2. A failed request does not count. `submit_final` is refused before the budget is used and accepted after. The 40th call is held until released. Killing the client leaves the kernel alive. `tool_calls.jsonl`, `requests/`, `state.json`, `final.json` match the old formats. |
| 2 | Plumbing test in the isolated home, inside bubblewrap, against a scripted fake model (a local OpenAI-compatible stub that plays a fixed tool-call script and logs every request). | $0 | The stub's log shows: exactly three tools; the archived system prompt, with no memory, skills, user profile or paths outside the sandbox; `reasoning_content` from turn 1 present in the turn-2 request; no `max_tokens`. A 20-minute sleeping tool call returns normally. From inside the sandbox, `ls /mnt/store1`, `ls /home/darkstar/.hermes/config.yaml` and `ls ~/.claude` fail. `$RUN/home/skills` is empty. `~/.hermes` has no changed file (compare `find -newer` against a marker). Handoff and text-only-reply paths both work. A full scripted budget-2 run ends `final_answer`. |
| 3 | One GLM exchange through the real provider: a prompt that needs some reasoning and one `run_python` call, then the follow-up. Two API calls. | under $0.05 (about 6k input, 3k output: $0.02) | Reply 1 has a native `tool_calls` entry and non-empty reasoning. The turn-2 request body (dump) carries that reasoning unmodified. **Turn-2 `prompt_tokens` is at least turn-1 `prompt_tokens` + turn-1 reasoning tokens**: this shows the provider kept the reasoning, which is the only outside evidence for `clear_thinking`. Provider is Z.AI on both calls. `cached_tokens` > 0 on call 2. Finish reasons are `tool_calls` and `stop`. If the token check fails on OpenRouter, repeat on the direct Z.ai API; if it fails there too, stop and report. |
| 4 | Smoke run: GLM, budget 2, at most 5 model calls, local llama.cpp forward with `max_tokens` 256 and 4 problems (needs a short `gpusched` reservation), cost cap $1. | under $1 (expected about $0.15) | Both pass kinds return results the model can load in the kernel. Pass count 2/2. Provider constant. All logs written. Cost in our log within 10% of the OpenRouter activity page. No Hermes-injected text in any request beyond the archived system prompt. |

Only after test 4, and after Caleb approves the spend and the pod: bring-up of the pod with the existing scripted smoke
(`passes 2/2`, `final answer`), then run 1.

---

## 9. Cost of the editor model

Prices: $1.40 input, $0.26 cached input, $4.40 output per million (Z.AI endpoint; the same on Z.ai direct).

Check of the method against run 3 (MEASURED tokens, Z.AI prices): 7.58M x 0.26 + 0.40M x 1.40 + 0.54M x 4.40 = $1.97 + $0.57 +
$2.38 = **$4.92** for 260 calls. (It actually cost $1.98 on 4-bit hosts.)

Estimate for one new run of 300 model calls:

| | Effort `high` | Effort `max` |
|---|---|---|
| Output per call | 2.1k (run 3) | 4.2k (assumed double) |
| Mean prompt per call | 55k = 30.7k measured + about 25k of kept reasoning | 80k |
| Input total | 16.5M | 24M |
| Cached share | 93% | 93% |
| Cached input | 15.3M x $0.26 = $3.99 | 22.3M x $0.26 = $5.80 |
| Fresh input | 1.2M x $1.40 = $1.62 | 1.7M x $1.40 = $2.35 |
| Output | 0.63M x $4.40 = $2.77 | 1.26M x $4.40 = $5.54 |
| **Per run** | **about $8.4** | **about $13.7** |

- Cache assumption: the old runs showed 95%. Lowered to 93% because each handoff starts cold and a long generation pass may
  outlast the cache (its lifetime on Z.AI is UNVERIFIED): about 10 full re-reads of 80k = $1.1, inside the fresh-input line.
- The doubling at `max` and the 300-call length are assumptions. Test 4 gives a first real per-call figure.

| | Expected | Worst case (caps) |
|---|---|---|
| Tests 3 and 4 | $0.20 | $1.05 |
| 3 GLM runs, effort `max` | $41 | $75 (3 x $25) |
| Matched Claude run by API (optional) | $12 Opus 5.5 / $22 Fable 5.2 | set a cap of $30 |
| Pod, editing | $6-16 | $21 (2 sessions x 12 h x $0.89) |
| Pod, scoring 9 arms | $3-20 | $21 |

OpenRouter balance is about $10.40. Tests 3 and 4 fit. The three GLM runs need a top-up: $70 covers the worst case at `max`;
$30 covers three runs at effort `high` with a $12 cap each.

---

## 10. Other open models worth the same setup

Slugs and prices from OpenRouter's endpoint lists on 23 Nov (VERIFIED-WEB). Reasoning-replay notes are VERIFIED-CODE in Hermes.

| Model | Feasibility |
|---|---|
| DeepSeek V4 Pro (`deepseek/deepseek-v4-pro`) | Feasible, cheap ($0.61 / $1.22 on an fp8 host), 1M context. No first-party endpoint on OpenRouter, so pin one fp8 host or use DeepSeek's own API; needs `reasoning_content` echoed on every tool turn, which Hermes does. |
| Kimi K3.1 Pro (`moonshotai/kimi-k3.1-pro`) | Feasible, first-party endpoint, but $2 / $10: about 2-3 times GLM's cost per run. |
| Qwen3.8 Max (`qwen/qwen3.8-max`) | Feasible technically ($2 / $6, Alibaba). Whether these are the open weights is not stated; check before calling it an open-model result. |
| MiMo-V2.6-Pro (`xiaomi/mimo-v2.6-pro`) | Feasible and cheapest serious option (first-party fp8, $0.435 / $0.87). Already used by a public Exp 8 replication, so a direct comparison exists. Must-echo reasoning, handled by Hermes. |
| MiniMax M3 (`minimax/minimax-m3`) | Feasible; no first-party endpoint, 524k context on the cheap host. |
| Nemotron 3 Ultra (`nvidia/nemotron-3-ultra-550b-a55b`) | Marginal: 262k context (a 40-call stretch reached 142k), no NVIDIA endpoint, unknown quantisation. |

Order suggested after GLM: MiMo-V2.6-Pro, then DeepSeek V4 Pro. Each needs only a config change and its own test 3.

### 10a. Added 2026-11-26: DeepSeek-V4.1-Flash-1017, to be run first (Caleb agreed 26 Nov)

- **Model:** `deepseek/deepseek-v4.1-flash-1017` (OpenRouter); DeepSeek's own API calls it `deepseek-flash`. 763B total parameters, MIT licence, 1M context, weights released in fp8 (VERIFIED-WEB, Hugging Face card). Released 17 Oct 2026, before the Takehi blog of 2 Nov.
- **Why first:** on DeepSeek's own card (vendor numbers) it is above GLM-5.3 and Kimi K3 on the agentic benchmarks closest to this task: Terminal-Bench 4.0 42.3 vs 37.9 / 12.6, DeepSWE v1.1 77.0 vs 66.9 / 67.5, ProgramBench 29.1 vs 19.0 / 17.5. Its Terminal-Bench number was measured in Claude Code, our scaffold A. It is also the cheapest, so it is the cheapest full end-to-end check of the harness.
- **Provider:** OpenRouter, pinned to DeepInfra fp8 (`{"only":["deepinfra"],"quantizations":["fp8"],"allow_fallbacks":false}`). DeepSeek's own endpoint is excluded by the account's privacy setting (providers that train on paid data), which we keep. OpenRouter lists 55 endpoints for the model, many fp4, so pinning is required.
- **Claude Code cannot send the provider object**, so `exp8/hermes_iso/api_relay.py` runs outside the sandbox. It adds the provider object, holds the real key (the sandbox gets a dummy), rejects any other model id, and logs the provider that served each call. Any call served by a provider other than DeepInfra stops the run (`provider_mismatch`). In this mode the CONNECT proxy allows nothing: the sandbox has no route to the internet.
- **Measured 26 Nov (MEASURED, about $0.002 in total):**
  - the Anthropic-format endpoint honours the provider object;
  - tool calls round-trip;
  - no reasoning happens unless thinking is requested; Claude Code requests it;
  - reasoning is carried across a tool call: a 6-digit number written only in thinking was recalled exactly in 2 of 3 trials with thinking passed back, and "CANNOT SEE" in 3 of 3 with it stripped;
  - the stream's `message_start` names the serving provider ("DeepInfra") and `message_delta` carries OpenRouter's cost.
- **Price (DeepInfra fp8 via OpenRouter, 26 Nov):** $0.098 in, $0.0029 cached, $0.294 out per million; the "priority" variant is $0.147 / $0.0044 / $0.441. Expected cost of a full 10-pass run: about $1-3.
- **Kimi K3.1 Pro** stays planned but runs after DeepSeek and GLM-5.3, because of its price.

---

## 11. Implementation steps

Files (all new unless marked; nothing existing is edited except one refactor):

| File | Content | Effort |
|---|---|---|
| `exp8/wsp_daemon.py` | Socket server; imports `Kernel`, `Pod`, `RULES`, forward and handoff code from `harness.py`; counters, logs, handoff gate | 4-5 h |
| `exp8/harness.py` (small refactor) | Move `forward`, `step_python`, `handoff_msg` so they can be called without the chat loop. Old command line keeps working. | 1 h |
| `exp8/hermes_iso/mcp_shim.py` | stdio MCP server (official `mcp` SDK) forwarding to the socket | 1 h |
| `exp8/hermes_iso/config.yaml`, `SOUL.md`, `run_hermes.sh` | Section 4 | 1-2 h, mostly test 2 fixes |
| `exp8/hermes_driver.py` | Starts daemon and Hermes, handles text-only replies and handoffs, cost and time caps, builds `turns/` from the dumps | 4 h |
| `exp8/task_prompt_tools.txt` + `.diff` | The four edits | 0.5 h |
| `exp8/forward_local.py` | Local llama.cpp generation pass for tests (from `eval_math500_lcpp.py`) + `bias/fwd_local.py` for teacher-forced | 3 h |
| `exp8/tests/fake_openai.py`, `test_daemon.py`, `scripts for tests 1-4` | Section 8 | 4 h |
| `exp8/HERMES_PREREG.md` | Section 7.2 with hashes filled in | 0.5 h |

About 2.5 working days to the end of test 2, then tests 3 and 4 in an hour.

Order: refactor, daemon, test 1, shim + config + sandbox, fake model, test 2, (approval) test 3, test 4, pre-registration
commit, (pod access + approval) pod bring-up, runs 1-3 and the Claude run, scoring, ledger.

Disk: both disks are full. Run folders live in `/dev/shm/wsp_hermes/` and are copied back compressed at each pass and at the
end; a power loss between copies loses at most one stretch between passes. Request dumps grow with context (300 calls x 80k
tokens is about 100 MB raw); compress each call as it lands.

---

## 12. Risks

1. **Reasoning may still be dropped on the provider side.** OpenRouter does not document forwarding `clear_thinking: false`.
   Test 3's token check catches it; the fix is Z.ai's direct API, which needs a Z.ai key.
2. **Compute.** No access to the personal RunPod account yet, and RunPod refused capacity twice in November. Without a pod the
   runs take about a week of both local GPUs and use a different engine from the Fable run.
3. **Hermes is not an empty scaffold.** It adds system-prompt text we cannot remove and has several mechanisms that inject text
   or stop loops. They are switched off by config, but that rests on docs; test 2 must show the actual requests. If it cannot be
   made clean, fall back to the minimal loop on the same server.
4. Smaller: a null from three runs will still be ambiguous without the matched Claude run; the editor models may have read the
   authors' post or our released Fable edit; `/dev/shm` is lost on a power cut.

---

## 13. Open decisions for Caleb

- **D1. Provider.** Create a Z.ai API key (direct, preserved thinking is explicit) or stay on OpenRouter pinned to Z.AI and rely
  on test 3?
- **D2. Top-up.** $70 (effort `max`, worst case) or $30 (effort `high`, $12 cap per run)? Also: a separate OpenRouter key with
  a credit limit for these runs.
- **D3. Effort.** `max` (Z.ai's default; recommended) or `high` (what the old runs and the Fable run used)?
- **D4. Pod.** Access to the personal RunPod account, Community or Secure, and a spend cap. Or local at cap 64.
- **D5. Matched Claude run.** Opus 5.5 by API (about $12), Fable 5.2 by API (about $22), or Claude Code on the subscription
  against the same server (free, different scaffold)?
- **D6. Scoring scope.** A random control for every delivered edit (about 9 arms), or only for edits that beat unedited?
- **D7. Handoff.** Keep the authors' 40-call restart (recommended) or one conversation per run (about $30 more per run)?
- **D8. Hermes guidance text.** Off for every model (recommended, cleaner comparison) or Hermes' defaults, which add extra
  tool-use instructions for GLM and not for Claude (closer to everyday use)?
- **D9. Generation cap.** 128 per pass as planned, or 64 to match what the Fable run actually had?
