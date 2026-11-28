```python
# Hypothesis: stronger first test to ensure a visible effect; rebuild E2 at rho=0.8 and prepare pass-5 request on dev items
make_E2(0.8)
print(len(dev_ids)); ids5=list(dev_ids)[:1024]
print(collections.Counter(items_q for items_q in [S1[i]['question_index'] if i in S1 else 'x' for i in ids5]))
json.dump({"type":"score","model":"both","items":ids5,"rotate":0},open('/work/req5.json','w'))
with open('/work/notes.md','a') as fh: fh.write("- Findings (pass2/4 analysis): final-token ambiguity reader QR2[l] (ambig +2.5 vs disambig -2.5, sd 1.2, partly length-confounded); option-token 'unknown' reader KR2[l] (unknown content/newline ~+10-12 vs person 0, holds out across unknown phrasings z>10 content). Model fails to link them.\n- E2: QK coupling in L19,L23: add alpha*QR2/wln to q_proj row j (non-rotary dim) of each head, beta*KRs/wln to k_proj row j; rho scales. Dropped E1. Pass5 = both, dev, rot0, rho=0.8.\n")
```