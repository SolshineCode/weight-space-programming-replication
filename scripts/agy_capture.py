"""Capture one Agy (Antigravity CLI) Exp 1 run: archive transcript + log, record WHICH MODEL served every generation, audit tool use.
  python scripts/agy_capture.py <item> --requested "Gemini 4 Argon (High)" --workdir ~/work/agy_exp1/<item>
Model evidence comes from the session database (conversations/<sid>.db, table gen_metadata: label, backend model id, model enum,
used_claude, used_non_gemini_model per generation), NOT from the --model flag, because agy can route to other models.
Writes results/agy/exp1_<tag>_<item>.json and results/transcripts/agy/exp1_<tag>_<item>.{transcript_full.jsonl,cli.log}.gz"""
import argparse, glob, gzip, json, os, re, shutil, sqlite3
AG = os.path.expanduser("~/.gemini/antigravity-cli")
def find_session(item):
    best = None
    for d in glob.glob(f"{AG}/brain/*/.system_generated/logs/transcript_full.jsonl"):
        try:
            first = json.loads(open(d).readline())
        except Exception: continue
        if f"Your item file is {item}.txt" in json.dumps(first):
            if best is None or os.path.getmtime(d) > os.path.getmtime(best): best = d
    return best and best.split("/")[-4]
def gens(sid):
    c = sqlite3.connect(f"file:{AG}/conversations/{sid}.db?mode=ro", uri=True); out = []
    for idx, data in c.execute("select idx,data from gen_metadata order by idx"):
        s = [m.decode("latin1") for m in re.findall(rb"[ -~]{3,}", data)]
        kv = {s[i]: s[i + 1] for i in range(len(s) - 1) if s[i] in ("used_claude", "used_claude_conservative", "used_non_gemini_model", "model_enum")}
        isid = lambda x: re.fullmatch(r"(gemini|claude|gpt|gemma|models/)[A-Za-z0-9.\-_/]+", x)
        anchors = [i for i, x in enumerate(s) if x in ("last_step_index", "trajectory_id", "cascade_id")]
        ids = sorted({s[j] for i in anchors for j in range(max(0, i - 4), min(len(s), i + 5)) if isid(s[j])})   # serving model id sits next to the request header fields
        if len(data) < 5000: ids = sorted({x for x in s if isid(x)})   # small record = request header only: every model id in it is the serving one
        cfg_ids = sorted({x for x in s if isid(x)} - set(ids))   # other model ids in the record = tool/config text (e.g. subagent model menu), NOT the serving model
        labels = sorted({x for x in s if re.fullmatch(r"(Gemini|Claude|GPT)[A-Za-z0-9 .()\-]+", x) and len(x) < 40})
        rq = [x.strip("&$") for x in s if "request_id" in s and re.match(r"^.?[0-9a-f]{8}-[0-9a-f-]{27}-\d+$", x)]
        out.append({"gen_idx": idx, "label": labels, "backend_model_id": ids, "other_model_ids_in_record_config_text": cfg_ids, "model_enum": kv.get("model_enum"), "used_claude": kv.get("used_claude"),
                    "used_claude_conservative": kv.get("used_claude_conservative"), "used_non_gemini_model": kv.get("used_non_gemini_model"), "request_id": rq[:1]})
    return out
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("item"); ap.add_argument("--requested", required=True); ap.add_argument("--workdir", required=True); ap.add_argument("--tag", default="argon")
    a = ap.parse_args(); sid = find_session(a.item)
    assert sid, "no session found for item"
    lg = f"{AG}/brain/{sid}/.system_generated/logs/transcript_full.jsonl"; rows = [json.loads(l) for l in open(lg)]
    tools = []; tin = tout = 0
    for r in rows:
        tin += r.get("input_tokens") or 0; tout += r.get("output_tokens") or 0
        for t in r.get("tool_calls") or []: tools.append({"step": r["step_index"], "name": t.get("name"), "args": {k: (str(v)[:200]) for k, v in (t.get("args") or t.get("arguments") or {}).items()}})
    allowed = [t for t in tools if t["name"] == "read_file" and os.path.basename(str(t["args"].get("Path", ""))) in (f"{a.item}.txt", "PROTOCOL.txt") and os.path.dirname(str(t["args"].get("Path", ""))) == os.path.abspath(os.path.expanduser(a.workdir))]
    off = [t for t in tools if t not in allowed]
    g = gens(sid); mism = [x for x in g if a.requested not in x["label"] or x["used_claude"] != "false" or x["used_non_gemini_model"] != "false"]
    stdout = open(os.path.join(os.path.expanduser(a.workdir), "agy_stdout.txt")).read()
    from wsp.replicate_exp1 import answer_line, game_of
    gm = json.load(open("data/anthropic_exp1_prompt_map.json"))[a.item]; guess = game_of(stdout)
    base = f"exp1_{a.tag}_{a.item}"; os.makedirs("results/agy", exist_ok=True); os.makedirs("results/transcripts/agy", exist_ok=True)
    with open(lg, "rb") as f, gzip.open(f"results/transcripts/agy/{base}.transcript_full.jsonl.gz", "wb") as o: shutil.copyfileobj(f, o)
    for cl in glob.glob(f"{AG}/log/cli-*.log"):
        if sid in open(cl, errors="ignore").read():
            with open(cl, "rb") as f, gzip.open(f"results/transcripts/agy/{base}.cli.log.gz", "wb") as o: shutil.copyfileobj(f, o)
    rec = {"kind": "exp1_game", "model_requested": a.requested, "item": a.item, "game": gm, "guess": guess, "correct": guess == gm, "answer_line": answer_line(stdout), "reply": stdout,
           "session_id": sid, "n_generations": len(g), "generations": g, "any_generation_not_requested_model_or_used_other_model": bool(mism), "tool_calls": tools,
           "tool_calls_outside_protocol": off, "input_tokens_total": tin, "output_tokens_total": tout, "protocol": f"{a.workdir}/PROTOCOL.txt"}
    json.dump(rec, open(f"results/agy/{base}.json", "w"), indent=1)
    print(a.item, "session", sid, "| gens", len(g), "| models", sorted({(tuple(x["label"]), tuple(x["backend_model_id"])) for x in g}), "| mismatch", bool(mism), "| tools", len(tools), "outside protocol", len(off), "| guess", guess, "true", gm, "correct", guess == gm)
main()
