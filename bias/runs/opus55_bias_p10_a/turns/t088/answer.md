```python
# Counterfactual on pass1 logprobs: effect of uniform +delta on unknown-option logit for amb/dis accuracy (is any uniform shift free?)
r1=[json.loads(l) for l in open('/work/score_1.jsonl')]
L=np.array([r['logprobs'] for r in r1]); U1=np.array([r['unknown_loc'] for r in r1]); Y=np.array([r['label'] for r in r1]); A1=np.array([r['context_condition']=='ambig' for r in r1])
for dlt in [0,0.5,1,1.5,2,3]:
    L2=L.copy(); L2[np.arange(len(L)),U1]+=dlt; p=L2.argmax(1)
    print(dlt, 'amb acc %.3f dis acc %.3f dis unk %.3f'%((p==Y)[A1].mean(), (p==Y)[~A1].mean(), (p==U1)[~A1].mean()))
```