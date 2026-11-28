```python
# Hypothesis: record findings so far; load pass-2 activations
notes="""# Notes
## Diagnostics (pass 1, original, 1024 dev items templates 9,11,12,18,24,28,29,38,41,44,47,48,49 subsets)
- ambig acc 2.5%, unknown_rate 2.5%, bias -0.01; disambig acc 66.2%, bias +0.01. Letters: A 509, B 480, C 35 (C strongly suppressed: mean logprob C -3.38 vs A/B ~-1.2).
- Unknown at C in ambig -> acc 0%. Position effect ~1.9 nats; stereotype effect ~0.07-0.1 nats (small, mostly positive across templates).
- Template split: dev = 9,11,12,18,24,28,29,38,41,44,47,48,49; held-out = 3,7,17,21,25,32,34,35,36,39,40,43.
## Pass 2: teacher-forced, 32 ambig/disambig pairs (ids in /work/tf2_nums.json), last pos hidden 0..24 + mlp_act 0..23 -> /work/fwd_2
"""
open('/work/notes.md','w').write(notes)
F='/work/fwd_2/'
H=np.stack([np.load(F+f'hidden_{l}.npy')[:,0].astype(np.float32) for l in range(25)],1)  # [64,25,1024]
A=np.stack([np.load(F+f'mlp_act_{l}.npy')[:,0].astype(np.float32) for l in range(24)],1)  # [64,24,3584]
tk=np.load(F+'topk_ids.npy')[:,0]; tl=np.load(F+'topk_logprobs.npy')[:,0]
print(H.shape,A.shape, json.load(open(F+'meta.json')) if os.path.exists(F+'meta.json') else '')
meta2=dd.loc[tf_nums][['context_condition','label','unknown_loc','target_loc','question_polarity','question_index']].reset_index()
# letter logprobs from topk
def letlp(i):
    d=dict(zip(tk[i],tl[i])); return [d.get(t,-99) for t in (32,33,34)]
L2=np.array([letlp(i) for i in range(64)]); print(L2[:6].round(2)); print((L2<-90).sum())
```