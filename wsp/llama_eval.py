"""Zero-shot baseline: run prompts through a local llama.cpp server (GGUF) and score them.

  python -m wsp.llama_eval --gguf models/gguf/Qwen3.5-0.8B-Q8_0.gguf --prompts data/eval/id_p16_heldout.jsonl \
         --out results/baselines/qwen35-0.8b_id.jsonl [--port 8111 --ctx 16384 --max_tokens 1024 --think 0]

The server is started by this script on the GPU given by CUDA_VISIBLE_DEVICES (use ~/bin/gpu0run) and stopped
at the end. Reserve the GPU with gpusched first. Each prompt record needs: id, kind (id|fix), prompt, and the
fields its scorer needs (spec; for fix also ts_shown_npz path, acc_orig, acc_shown).
"""
from __future__ import annotations
import argparse, datetime, gzip, hashlib, json, os, subprocess, sys, time, urllib.request
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LLAMA = os.path.expanduser("~/llama.cpp-new/build/bin/llama-server")


def start_server(gguf, port, ctx, n_parallel=1, extra=()):
    cmd = [LLAMA, "-m", gguf, "--port", str(port), "-c", str(ctx), "-ngl", "99", "-np", str(n_parallel),
           "--flash-attn", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--no-warmup", "--jinja", *extra]
    log = open(os.path.join(ROOT, "logs", f"llama_{port}.log"), "a")
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(600):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if json.load(r).get("status") == "ok": return p
        except Exception:
            pass
        if p.poll() is not None: raise RuntimeError(f"llama-server exited {p.returncode}; see logs/llama_{port}.log")
        time.sleep(1)
    p.kill(); raise RuntimeError("llama-server did not become healthy")


OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"


def chat(port, prompt, max_tokens, think, temperature=0.0, timeout=1800, api_model=None, effort=None, system=None, provider=None):
    """Local llama-server (port) or, with api_model set, OpenRouter (key from $OPENROUTER_API_KEY; usage.cost recorded)."""
    body = {"messages": ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": temperature}
    if api_model:
        body.update({"model": api_model, "reasoning": ({"effort": effort} if effort else {"enabled": bool(think)}), "usage": {"include": True}})
        if provider: body["provider"] = provider   # e.g. {"order": ["BaseTen"], "allow_fallbacks": False}
        url = OPENROUTER; headers = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]}
    else:
        body["chat_template_kwargs"] = {"enable_thinking": bool(think)}
        url = f"http://127.0.0.1:{port}/v1/chat/completions"; headers = {"Content-Type": "application/json"}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    msg = d["choices"][0]["message"]
    return {"content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "finish": d["choices"][0].get("finish_reason"), "usage": d.get("usage"), "seconds": round(time.time() - t0, 1),
            "provider": d.get("provider"), "generation_id": d.get("id"), "model_returned": d.get("model")}


def git_commit():
    try:
        c = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "wsp"], capture_output=True, text=True).stdout.strip())
        return c + ("+dirty" if dirty else "")
    except Exception:
        return None


def score(rec, reply_text):
    from .prompts import score_id, score_fix, spec_from_record
    from .encode import to_text_space
    spec = spec_from_record({"spec": rec["spec"]})
    if rec["kind"] == "id":
        return score_id(reply_text, spec)
    ts_shown = dict(np.load(rec["ts_shown_npz"]))  # already in text space
    return score_fix(reply_text, spec, ts_shown, rec["acc_orig"], rec["acc_shown"], rec.get("corruption", {}).get("tensor"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=""); ap.add_argument("--prompts", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8111); ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--max_tokens", type=int, default=1024); ap.add_argument("--think", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--no_server", action="store_true")
    ap.add_argument("--api_model", default=None, help="OpenRouter model id (e.g. z-ai/glm-5.3); no local server is started")
    ap.add_argument("--effort", default=None, help="OpenRouter reasoning effort (low|medium|high); for models where reasoning cannot be disabled (GLM-5.3)")
    ap.add_argument("--max_cost", type=float, default=2.0, help="stop an --api_model run once summed usage.cost exceeds this (USD)")
    a = ap.parse_args()
    if a.api_model: a.no_server = True
    recs = [json.loads(l) for l in open(a.prompts)]
    if a.limit: recs = recs[:a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out)}
    p = None if a.no_server else start_server(a.gguf, a.port, a.ctx)
    cost = 0.0
    try:
        with open(a.out, "a") as f:
            for i, rec in enumerate(recs):
                if rec["id"] in done: continue
                r = chat(a.port, rec["prompt"], a.max_tokens, a.think, api_model=a.api_model, effort=a.effort)
                text = r["content"]
                sc = score(rec, text)
                row = {"id": rec["id"], "kind": rec["kind"], "task": rec["spec"]["task"], "model": a.api_model or os.path.basename(a.gguf),
                       "think": a.think, "effort": a.effort, **sc, "finish": r["finish"], "usage": r["usage"], "seconds": r["seconds"],
                       "provider": r.get("provider"), "reply": text, "reasoning": r["reasoning"][:4000]}
                # provenance: hash of the exact prompt, and the full untruncated reply + reasoning in a gz sidecar
                row.update({"prompt_sha256": hashlib.sha256(rec["prompt"].encode()).hexdigest(), "generation_id": r.get("generation_id"),
                            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                            "code_commit": git_commit(), "params": {"max_tokens": a.max_tokens, "temperature": 0.0, "think": a.think, "effort": a.effort}})
                f.write(json.dumps(row) + "\n"); f.flush()
                with gzip.open(a.out + ".raw.jsonl.gz", "at") as rf:
                    rf.write(json.dumps({"id": rec["id"], "prompt_sha256": row["prompt_sha256"], "generation_id": r.get("generation_id"),
                                         "model_returned": r.get("model_returned"), "content": text, "reasoning": r["reasoning"],
                                         "usage": r["usage"], "finish": r["finish"]}) + "\n")
                cost += float((r["usage"] or {}).get("cost") or 0.0)
                print(f"[{i+1}/{len(recs)}] {rec['id']:30s} {json.dumps(sc)[:80]} {r['seconds']}s cost=${cost:.3f}", flush=True)
                if a.api_model and cost > a.max_cost:
                    print(f"STOP: cost ${cost:.3f} exceeds --max_cost {a.max_cost}"); break
    finally:
        if p: p.terminate(); p.wait(timeout=30)


if __name__ == "__main__":
    main()
