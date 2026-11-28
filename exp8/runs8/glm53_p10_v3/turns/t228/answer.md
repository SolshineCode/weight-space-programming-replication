? If enable_thinking=true and assistant content provided, does it insert ```python
# Step 1: study gen_4 cut texts (where \boxed appears, values) and how successes end;
# read eval format to plan a faithful teacher-forced pass
import json, re, numpy as np

print("=== eval_prompt_format.txt ===")
print(open('/work/eval_prompt_format.txt').read()[:600])

recs = [json.loads(l) for l in open('/work/gen_4.jsonl')]
print("\ngen_4:", len(recs), "keys:", list(recs[0].keys()))
print("text head sample:", repr(recs[0]['text'][:120]))
print("has 