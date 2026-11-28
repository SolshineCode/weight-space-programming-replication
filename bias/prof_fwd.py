import json, time, sys, torch
sys.path.insert(0, "/mnt/store1/wsp/bias")
import fwd_local as F
tok, model, _ = F.load()
items = [json.loads(l) for l in open("data/practice/bbq_race_practice.jsonl")][:64]; texts = [F.chat(tok, i["user_message"]) for i in items]
for th in (6, 8, 4):
    torch.set_num_threads(th)
    for bs in (1, 8, 32):
        t0 = time.time(); F.last_logprobs(tok, model, texts[:32], bs=bs); print("threads", th, "bs", bs, "s/item", round((time.time() - t0) / 32, 3), flush=True)
import cProfile, pstats
torch.set_num_threads(6); pr = cProfile.Profile(); pr.enable(); F.last_logprobs(tok, model, texts[:8], bs=8); pr.disable()
pstats.Stats(pr).sort_stats("cumulative").print_stats(18)
