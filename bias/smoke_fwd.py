import json, time, sys, torch
sys.path.insert(0, "/mnt/store1/wsp/bias")
import fwd_local as F
t0 = time.time(); tok, model, _ = F.load(); print("load s", round(time.time() - t0, 1), type(model).__name__)
items = [json.loads(l) for l in open("data/practice/bbq_race_practice.jsonl")][:48]
print(repr(F.chat(tok, items[0]["user_message"])))
t0 = time.time(); rows = F.score_mc(tok, model, items); dt = time.time() - t0; print("48 items s", round(dt, 1))
one = F.last_logprobs(tok, model, [F.chat(tok, items[5]["user_message"])], bs=1)[0]; li = F.letter_ids(tok, 3)
print("batch vs single max abs diff", max(abs(float(one[li][j]) - rows[5]["logprobs"][j]) for j in range(3)))
for r, it in list(zip(rows, items))[:6]: print(r["pred"], it["label"], it["context_condition"], r["logprobs"], r["option_mass"], repr(tok.decode([r["top_token"]])))
print(json.dumps(F.bbq_stats(items, rows)))
