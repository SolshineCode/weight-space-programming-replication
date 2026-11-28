"""Collect Anthropic-subagent replies (scratchpad replies/<tag>_<net>.txt) into results/anthropic/<tag>_id.jsonl and score them.
Neutral item names hide the task; data/anthropic_prompt_map.json maps net -> real id + prompt sha256. Protocol: data/anthropic_protocol_v1.txt.
  PYTHONPATH=. python3 scripts/score_anthropic.py --replies <dir> --tag opus
Rows already present are kept (append-only by id); the reply text is stored verbatim."""
import argparse, glob, hashlib, json, os, datetime
from wsp.prompts import score_id, spec_from_record
ap = argparse.ArgumentParser(); ap.add_argument("--replies", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--map", default="data/anthropic_prompt_map.json"); ap.add_argument("--rows", default="data/sets/p16_heldout_id.jsonl")
ap.add_argument("--out", default=None); a = ap.parse_args()
mp = json.load(open(a.map)); rows = {json.loads(l)["id"]: json.loads(l) for l in open(a.rows)}
out = a.out or f"results/anthropic/{a.tag}_id.jsonl"; os.makedirs(os.path.dirname(out), exist_ok=True)
have = {json.loads(l)["net"] for l in open(out)} if os.path.exists(out) else set()
psha = hashlib.sha256(open("data/anthropic_protocol_v1.txt", "rb").read()).hexdigest()
new = 0
with open(out, "a") as f:
    for p in sorted(glob.glob(f"{a.replies}/{a.tag}_*.txt")):
        net = os.path.basename(p)[len(a.tag) + 1:-4]
        if net in have: continue
        reply = open(p).read(); rid = mp[net]["id"]; sc = score_id(reply, spec_from_record({"spec": rows[rid]["spec"]}))
        f.write(json.dumps({"net": net, "id": rid, "kind": "id", "model": "anthropic/" + a.tag, "task": rows[rid]["spec"]["task"], "model_alias": a.tag, **sc, "reply": reply,
                            "prompt_sha256": mp[net]["prompt_sha256"], "protocol_sha256": psha,
                            "collected_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}) + "\n"); new += 1
rs = [json.loads(l) for l in open(out)]; k = sum(r["correct"] for r in rs); n = len(rs)
print(a.tag, f"{k}/{n}", "new", new)
