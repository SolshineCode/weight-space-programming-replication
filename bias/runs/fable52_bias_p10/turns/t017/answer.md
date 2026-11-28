```python
# Hypothesis: none - verify typed texts via token lengths, load hidden states, check logit lens at final layer vs scored log-probs.
lens_int=[len(tok.encode(t['text']).ids) for t in T2]
print(meta['texts'], meta['max_len'], 'length mismatches:', [i for i,(a,b) in enumerate(zip(meta['lengths'],lens_int)) if a!=b])
H=np.stack([np.load('/work/fwd_2/hidden_%d.npy'%l)[:,0,:].astype(np.float32) for l in range(25)])
print(H.shape, np.linalg.norm(H,axis=-1).mean(1).round(1))
tk=np.load('/work/fwd_2/topk_ids.npy'); tl=np.load('/work/fwd_2/topk_logprobs.npy'); print(tk.shape, tk[:3,0], tl[:3,0].round(3))
E=load_original('model.language_model.embed_tokens.weight'); nw=load_original('model.language_model.norm.weight').numpy()
EA=E[[32,33,34]].numpy(); print(np.linalg.norm(EA,axis=1), nw[:5], nw.mean())
```