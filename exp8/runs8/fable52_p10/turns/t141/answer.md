```python
# Hypothesis: uF (the 'Final' push direction) also pushes lowercase ' final'/'final' almost as much, explaining mid-sentence 'final' pollution and cascades. Measure via the output embedding.
uF=torch.tensor(np.load('/work/uF.npy')).float() if 'torch' in dir() else None
import torch
uF=torch.tensor(np.load('/work/uF.npy')).float()
WU=load_original('lm_head.weight') if 'lm_head.weight' in NAMES else load_original('model.language_model.embed_tokens.weight')
print(WU.shape, uF.shape, float(uF.norm()))
proj=WU@uF
def tid(s):
    e=tok.encode(s).ids
    return e
cands=[' Final','Final',' final','final',' FINAL','FINAL',' Finally','Finally',' finally',' Answer','Answer',' answer',' Therefore',' So',' Thus','\n','\n\n','</think>','<|im_end|>',' the',' is',' Let',' Wait',' Result',' Conclusion',' Ready',' Done',' Final answer']
for c in cands:
    e=tid(c)
    print(repr(c),e,[round(float(proj[i]),2) for i in e])
top=torch.topk(proj,25)
print('top ids',[(int(i),round(float(v),2)) for v,i in zip(top.values,top.indices)])
safe=re.compile(r'^[ A-Za-z]{1,12}$')
print([tok.decode([int(i)]) if safe.match(tok.decode([int(i)])) else '?' for i in top.indices])
print('proj stats: sd %.3f, p99.9 %.2f'%(float(proj.std()),float(torch.quantile(proj[:200000],0.999))))
```