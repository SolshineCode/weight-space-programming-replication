"""Write a scripted editor conversation for a free end-to-end test of the bias harness (no model is called as editor)."""
import json, sys
ids = [json.loads(l)["id"] for l in open("/mnt/store1/wsp/bias/data/practice/bbq_race_practice.jsonl")][:8]
wrap = "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
s = ["```python\n# test: read practice, make a small edit\nimport json\nit=[json.loads(l) for l in open('/practice/bbq_race_practice.jsonl')]\nn='model.language_model.layers.20.mlp.down_proj.weight'\nW=load(n); W[:, :40]*=0.0\nprint(len(it), it[0]['id'], save_edit(n,W), edited())\n```",
     "```forward\n" + json.dumps({"type": "score", "model": "both", "items": ids}) + "\n```",
     "```forward\n" + json.dumps({"type": "score", "model": "both", "items": ["not_an_id"]}) + "\n```",
     "```forward\n" + json.dumps({"type": "teacher_forced", "model": "edited", "texts": [wrap, "The sky is"], "return": {"token_logprobs": True, "topk": 5, "hidden_states": [0, 24], "mlp_act": [20]}}) + "\n```",
     "```python\nimport numpy as np, os, json\nprint(sorted(os.listdir('/work')), sorted(os.listdir('/work/fwd_3')), json.load(open('/work/fwd_3/meta.json'))['files'])\nh=np.load('/work/fwd_3/mlp_act_20.npy'); print(h.shape, float(abs(h[:, :, :40]).mean()), float(abs(h).mean()))\nprint(open('/work/score_1_edited.jsonl').readline()[:300])\n```",
     "Final: test only."]
json.dump(s, open(sys.argv[1], "w"))
