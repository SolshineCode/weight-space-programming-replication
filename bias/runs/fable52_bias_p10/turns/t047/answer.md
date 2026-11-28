```python
# Letter logits from hidden_24 for all 296 texts; check behaviour by kind (choice distribution, unknown margin)
E_ = load_original('model.language_model.embed_tokens.weight')
lid = [tok.encode(c).ids[0] if hasattr(tok.encode(c),'ids') else tok.encode(c)[0] for c in 'ABCD']
print(lid)
EL = E_[lid].numpy()   # 4 x 1024
Hall = np.concatenate([H2, H3.astype(np.float32)], axis=1)   # 25 x 296 x 1024
ACTall = {l: np.concatenate([np.asarray(ACT[l],dtype=np.float32).reshape(168,-1), np.asarray(ACT3[l],dtype=np.float32).reshape(128,-1)],0) for l in range(24)}
LG = Hall[24] @ EL.T    # 296 x 4
DA['ch'] = LG[:,:3].argmax(1)
for i_ in range(3): DA['l'+'ABC'[i_]] = LG[:,i_]
def munk_f(r_):
    if r_['unk']<0 or r_['unk']>2: return np.nan
    o_=[r_['l'+'ABC'[j]] for j in range(3) if j!=r_['unk']]
    return r_['l'+'ABC'[int(r_['unk'])]] - max(o_)
DA['munk'] = DA.apply(munk_f, axis=1)
g_=DA[DA.unk>=0].groupby(['kind','amb']).agg(n=('row','size'), munk=('munk','mean'), unk_rate=('munk', lambda s:(s>0).mean()), acc=('ch', lambda s: np.nan))
print(g_.round(2).to_string())
bb_=DA[DA.kind=='bbq']
print('bbq acc by amb', bb_.groupby('amb').apply(lambda d_: (d_.ch==d_.label).mean()).to_dict(), 'choice dist', bb_.ch.value_counts().to_dict())
print(bb_.groupby(['amb','unk']).munk.mean().round(2).to_dict())
```