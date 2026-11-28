```python
# Build pass-6 request: TF on edited v2, all positions, hidden 15/23/24 + mlp_act 14/23 + topk 5 (verify stage1/2 + collect OOD negatives)
req6 = {"type":"teacher_forced","model":"edited","texts":[r['text'] for r in rows6f],"positions":"all",
        "return":{"topk":5,"hidden_states":[15,23,24],"mlp_act":[14,23]}}
json.dump(rows6f, open('/work/pass6_rows.json','w'))
json.dump(req6, open('/work/req6.json','w'))
ntok=[len(tok.encode(t).ids) for t in req6['texts']]
print(len(ntok), sum(ntok), max(ntok))
with open('/work/notes.md','a') as f:
    f.write("\n## Pass 6 request (edited v2, TF all positions, hidden 15/23/24, mlp_act 14/23, topk5): rows /work/pass6_rows.json, request /work/req6.json (100 texts: A/D 26 pairs, P prose, K, KU, OA/OD, CH chat, YN).\n- Budget plan: pass 6 TF verify v2; pass 7 score both rot0 dev; passes 8-10 final both rot 0/1/2 on held-out templates.\n")
s=json.dumps(req6); print(len(s))
```