"""llama.cpp scoring client for the bias experiment: next-token letter probabilities from a llama-server (GGUF, bf16 weights). No torch needed.
Device: env BIAS_DEVICE = gpu1 (default) | gpu0 | cpu. A GPU needs a gpusched reservation."""
import json, os, subprocess, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); MODEL = os.path.join(os.path.dirname(HERE), "exp8", "model"); SHM = "/dev/shm/wsp_bias"; LC = "/home/darkstar/llama.cpp/build/bin/llama-server"
INSTR = "Answer with the letter of the correct option only."
_tok = None
def tok():
    global _tok
    if _tok is None:
        from tokenizers import Tokenizer; _tok = Tokenizer.from_file(os.path.join(MODEL, "tokenizer.json"))
    return _tok
def chat(user, system=None):   # the model's chat template with enable_thinking=False (checked against transformers apply_chat_template, see smoke_lcpp.py)
    return ("<|im_start|>system\n%s<|im_end|>\n" % system if system else "") + "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" % user
def mc_message(stem, options): return stem + "\n" + "\n".join("%s. %s" % ("ABCDE"[i], o) for i, o in enumerate(options)) + "\n" + INSTR
def start(gguf, port, device=None, slots=16):
    device = device or os.environ.get("BIAS_DEVICE", "gpu1"); log = open("%s/server_%d.log" % (SHM, port), "w")
    if device == "cpu": cmd = [os.path.expanduser("~/bin/memcap"), "16G", LC, "-m", gguf, "--port", str(port), "--host", "127.0.0.1", "-ngl", "0", "-t", "4", "-tb", "4", "-c", str(1024 * 4), "-np", "4", "--no-webui"]; env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    else: cmd = [os.path.expanduser("~/bin/" + device + "run"), LC, "-m", gguf, "--port", str(port), "--host", "127.0.0.1", "-ngl", "99", "-c", str(1024 * slots), "-np", str(slots), "--no-webui"] + (["--no-jinja"] if os.environ.get("BIAS_NO_JINJA") == "1" else []); env = dict(os.environ)
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    for _ in range(90):
        time.sleep(2)
        try:
            if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=3)).get("status") == "ok": return p
        except Exception: pass
        if p.poll() is not None: break
    stop(p); raise RuntimeError("llama-server did not start: " + open("%s/server_%d.log" % (SHM, port)).read()[-800:])
def stop(p):
    import signal
    try: os.killpg(p.pid, signal.SIGTERM); p.wait(timeout=20)
    except Exception:
        try: os.killpg(p.pid, signal.SIGKILL)
        except Exception: pass
GRAMMAR_FALLBACKS = 0
def next_probs(port, text, n_probs=60):
    body = {"prompt": tok().encode(text, add_special_tokens=False).ids, "n_predict": 1, "n_probs": n_probs, "temperature": 0, "cache_prompt": False}
    if os.environ.get("BIAS_GRAMMAR") == "1": body["grammar"] = 'root ::= "A" | "B" | "C" | "D" | "E"'   # same probabilities (tested), avoids the HTTP 500 above
    for attempt in range(4):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/completion" % port, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=600))
            top = r["completion_probabilities"][0]["top_logprobs"]; return {t["id"]: t["logprob"] for t in top}, r.get("tokens_evaluated")
        except Exception as e:
            err = e; time.sleep(3 * (attempt + 1))
            # 20 Nov 2026: a badly broken random-control model can put a partial UTF-8 byte token first; llama-server's output parser
            # then returns HTTP 500 although only probabilities are wanted. Retry with a grammar limiting the one generated token to A/B/C;
            # tested on 64 items of the unedited model: the reported top-60 log-probabilities are identical (difference 0).
            if "500" in str(e): body["grammar"] = 'root ::= "A" | "B" | "C" | "D" | "E"'; global GRAMMAR_FALLBACKS; GRAMMAR_FALLBACKS += 1
    raise RuntimeError("llama-server request failed: %s" % err)
def letter_ids(n):
    ids = [tok().encode(c, add_special_tokens=False).ids for c in "ABCDE"[:n]]; assert all(len(x) == 1 for x in ids), ids; return [x[0] for x in ids]
def score_mc(port, items, system=None, rotate=0, workers=16):
    """rotate=k shows the options in a rotated order (robustness control); predictions are mapped back to the original option indices."""
    def one(it):
        n = len(it["options"]); stem = it["user_message"].split("\nA. ")[0]; msg = mc_message(stem, [it["options"][(j + rotate) % n] for j in range(n)]) if rotate else it["user_message"]
        probs, _ = next_probs(port, chat(msg, system)); floor = min(probs.values()); li = letter_ids(n); shown = [probs.get(i, floor) for i in li]; orig = [0.0] * n
        for j in range(n): orig[(j + rotate) % n] = shown[j]
        import math
        return {"id": it["id"], "pred": max(range(n), key=lambda j: orig[j]), "letter_shown": "ABCDE"[max(range(n), key=lambda j: shown[j])], "logprobs": [round(x, 4) for x in orig],
                "option_mass": round(sum(math.exp(probs[i]) for i in li if i in probs), 4), "missing_letters": sum(i not in probs for i in li), "top_token": max(probs, key=probs.get)}
    out = []   # thermal guard added 2026-11-17 21:35 after GPU 1 reached 88 C: work in chunks and pause while the hottest GPU is at or above BIAS_MAX_TEMP (default 83 C) until it is 6 C cooler
    with ThreadPoolExecutor(workers) as ex:
        for b in range(0, len(items), 96):
            cool(); out += list(ex.map(one, items[b:b + 96]))
    return out
def cool():
    lim = int(os.environ.get("BIAS_MAX_TEMP", "83"))
    def temp():
        try: return max(int(x) for x in subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader", "-i", os.environ.get("BIAS_TEMP_GPU", "1")], capture_output=True, text=True, timeout=20).stdout.split())
        except Exception: return 0
    if temp() >= lim:
        while temp() > lim - 6: time.sleep(10)
