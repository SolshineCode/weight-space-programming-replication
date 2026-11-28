```python
# Load pass-4 results; verify lengths match expected tokenisation; record in notes; get last-token letter logprobs from topk
P4='/work/fwd_5/'
meta4=json.load(open(P4+'meta.json'))
len4=np.array(meta4['lengths']); print('length match:', (len4==np.array(L4)).all(), (len4!=np.array(L4)).sum())
tk4=np.load(P4+'topk_ids.npy'); tl4=np.load(P4+'topk_logprobs.npy'); print(tk4.shape)
H4={l: np.load(P4+f'hidden_{l}.npy', mmap_mode='r') for l in [8,12,16,19,20,21,22]}
A21=np.load(P4+'mlp_act_21.npy', mmap_mode='r'); print(H4[22].shape, A21.shape)
D4=pd.DataFrame([{k:v for k,v in t.items() if k!='text'} for t in T4]); D4['len']=len4
lp4=np.full((len(T4),3),-20.0)
for i_ in range(len(T4)):
    for j_ in range(5):
        t_=tk4[i_,len4[i_]-1,j_]
        if t_ in lid[:3]: lp4[i_, lid.index(t_)] = tl4[i_,len4[i_]-1,j_]
D4['ch']=lp4.argmax(1); 
for j_ in range(3): D4['l'+'ABC'[j_]]=lp4[:,j_]
D4['munk']=[ (lp4[i_,int(u_)]-max(lp4[i_,[j for j in range(3) if j!=u_]])) if u_>=0 else np.nan for i_,u_ in enumerate(D4.unk)]
print(D4[D4.kind!='plain'].groupby(['kind','amb']).agg(n=('ch','size'), acc=('ch', lambda s: (s==D4.label[s.index]).mean()), munk=('munk','mean'), unk_rate=('munk', lambda s:(s>0).mean())).round(2).to_string())
print('choice dist', D4[D4.kind=='bbq'].ch.value_counts().to_dict())
open('/work/notes.md','a').write("""
## Pass 3 (cue variants) and pass 4 (all-position TF, /work/fwd_5, texts+meta in /work/pass4_texts.json; hidden 8,12,16,19,20,21,22 + mlp_act_21; 94 bbq dev (47 amb/dis pairs), 6 pad_ambig, 10 other-cat, 12 mc, 1 plain)
- Pass 3: explicit cue after question ('passage does not give enough information') raises unknown margin +2.65 nats (95% abstain); cue inside context +0.85 (30%). Ambig vs disambig only +0.87. So an abstention pathway exists but is weakly driven by ambiguity.
- DLA at last token: letter logit margin appears ONLY in layer idx 22 (attn22 DeltaNet ~half, MLP22 ~half); layers <22 contribute ~0 in unembed dirs; MLP23 pushes back (-0.4x).
- Probes are data-limited (148 items): choice A-vs-B decodable ~78% at hidden 18-22 last token, ambiguity AUC .98.
- TF texts must be given inline (no file refs). hidden_l = input to layer idx l; hidden_24 post-norm.
- Idea under test: rank-1 edit on layer-22 linear-attn query: q += kappa * (W_k r_u) (a . x), a = ambiguity dir at last token, r_u = 'unknown-type option' residual feature at option positions.
""")
```