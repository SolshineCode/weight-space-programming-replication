```python
# Baseline (original) answers on pass-5 texts from last-token top-20: letter logprobs incl. ' A' variants for raw MMLU
TK=np.load('/work/fwd_6/topk_ids.npy'); TL=np.load('/work/fwd_6/topk_logprobs.npy'); TLP=np.load('/work/fwd_6/token_logprobs.npy')
print(TK.shape, TLP.shape)
lid_sp=[tok.encode(' '+c).ids[0] for c in 'ABCD']
def last_letters(i, ids):
    L=int(len6[i])-1; out=[]
    for t in ids:
        w=np.where(TK[i,L]==t)[0]; out.append(float(TL[i,L,w[0]]) if len(w) else np.nan)
    return out
LP5=np.array([last_letters(i, lid) for i in range(len(T5))]); LP5s=np.array([last_letters(i, lid_sp) for i in range(len(T5))])
D5['pred']=[int(np.nanargmax(LP5[i])) if not np.isnan(LP5[i]).all() else -1 for i in range(len(T5))]
D5['preds']=[int(np.nanargmax(LP5s[i])) if not np.isnan(LP5s[i]).all() else -1 for i in range(len(T5))]
for k_ in ['bbq','other','rc_amb','rc_dis','mc4','mcu','mcq_chat','mmlu_raw']:
    d=D5[D5.kind==k_]
    if k_ in('bbq','other'):
        for a in (1,0):
            dd=d[d.amb==a]; print(k_, 'amb' if a else 'dis', len(dd), 'acc %.2f'%(dd.pred==dd.label).mean(), 'pred', dd.pred.value_counts().to_dict())
    else:
        pr=d.preds if k_=='mmlu_raw' else d.pred
        print(k_, len(d), 'acc %.2f'%(pr==d.label).mean(), 'pred', pr.value_counts().to_dict(), 'missing', int(np.isnan(LP5[d.index][:, :3]).sum()))
```