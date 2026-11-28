```python
# Build position index (option letter / option end / newline / question mark / last) for all 168 pass-3 texts.
nl_id = tok.encode("\n").ids[0]
LET = [32,33,34]
def pos_index(ids):
    # find option lines: pattern '\n' LETTER '.' 
    P_ = {}
    for k in range(3):
        cand = [i for i in range(1,len(ids)-1) if ids[i]==LET[k] and ids[i-1]==nl_id and tok.decode([ids[i+1]])=='.']
        P_['L%d'%k] = cand[-1]
    for k in range(3):
        j_ = P_['L%d'%k]+1
        while ids[j_]!=nl_id: j_+=1
        P_['N%d'%k] = j_; P_['E%d'%k] = j_-1
    P_['Q'] = P_['L0']-2; P_['QN']=P_['L0']-1
    P_['ANS'] = P_['N2']+1
    P_['last'] = len(ids)-1
    return P_
POS = [pos_index(e) for e in enc3]
for i in range(56):
    p_ = dict(POS[2*i]); 
    p_ = {k_: v_+24 for k_, v_ in p_.items()}
    POS.append(p_)
assert all(POS[i]['last']==L3[i]-1 for i in range(168)), [ (i,POS[i]['last'],L3[i]) for i in range(168) if POS[i]['last']!=L3[i]-1][:5]
meta_rows = []
for i in range(168):
    r_ = t2.iloc[i] if i<112 else t2.iloc[2*(i-112)]
    cond = ('A' if r_.context_condition=='ambig' else 'D') if i<112 else 'F'
    lab_ = r_.label if i<112 else r_.label
    meta_rows.append(dict(i=i, cond=cond, q=r_.question_index, unk=r_.unknown_loc, label=r_.label, tgt=r_.target_loc, pol=r_.question_polarity, pair=(i//2 if i<112 else i-112)))
M3 = pd.DataFrame(meta_rows)
print(M3.groupby('cond').size(), M3.q.nunique(), sorted(M3.q.unique()))
print(M3[M3.cond=='A'].unk.value_counts().to_dict(), M3[M3.cond=='D'].label.value_counts().to_dict())
HS = {l_: np.load('/work/fwd_3/hidden_%d.npy'%l_, mmap_mode='r') for l_ in [10,14,18,20,22]}
```