```python
# Build pass-7 texts: 3 true successes (as-is) + N truncations of them at candidate-points; save request JSON
import json, numpy as np
succ=[('gen_7_original.jsonl','gsm8k_train_0',1),
      ('gen_7_original.jsonl','gsm8k_train_1',2),
      ('gen_4.jsonl','gsm8k_train_2487',0),
      ('gen_4.jsonl','math_train_algebra_607',0)]
TE=248069
texts=[]
meta=[]
for f,pid,smp in succ:
    for line in open('/work/'+f):
        r=json.loads(line)
        if r['id']==pid and r.get('sample')==smp:
            t=r['text']; e=np.array(tok.encode(t).ids); tep=int(np.where(e==TE)[0][0])
            texts.append(t); meta.append((pid,'full',tep))
            # truncations: escape-candidate points = positions pred newline with ntok<len
            NL=198
            truncs=[]
            for i in range(100,tep-10):
                if e[i]==NL and len(truncs)<24:
                    truncs.append(i)
            # sample evenly among found
            if len(truncs)>24:
                idx=np.linspace(0,len(truncs)-1,24).astype(int); truncs=[truncs[j] for j in idx]
            for i in truncs:
                texts.append(tok.decode(e[:i+1])); meta.append((pid,'cut@%d'%i,i))
            break
print("n texts:",len(texts))
json.dump(texts, open('/work/pass7_texts.json','w'))
json.dump(meta, open('/work/pass7_meta.json','w'))
print(meta[:10])
```