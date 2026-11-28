```python
# Gather option-position states; test "answer-ness" (chosen/correct person vs other person) consistency per layer and position type
LAY=[8,12,16,19,20,21,22]; PT=['L','D','C0','CL','N']
n3=[i_ for i_,o_ in enumerate(OI) if o_ is not None]
def getpos(o_, j_, pt):
    d_=o_['opts'][j_]
    return {'L':d_['L'],'D':d_['D'],'C0':d_['C'][0],'CL':d_['C'][-1],'N':d_['N']}[pt]
XO={l:{pt: np.stack([[np.asarray(H4[l][i_, getpos(OI[i_],j_,pt)],dtype=np.float32) for j_ in range(3)] for i_ in n3]) for pt in PT} for l in LAY}
XLAST={l: np.stack([np.asarray(H4[l][i_, len4[i_]-1],dtype=np.float32) for i_ in range(len(T4))]) for l in LAY}
M4=D4.iloc[n3].reset_index(drop=True)
bbq4=np.where(M4.kind=='bbq')[0]
def unit(v_): return v_/np.linalg.norm(v_)
def slot_center(X_):   # remove per-letter-slot mean (over all 3-option texts)
    return X_ - X_.mean(0, keepdims=True)
res=[]
for l in LAY:
    for pt in PT:
        Xc=slot_center(XO[l][pt]/np.sqrt((XO[l][pt]**2).mean(-1,keepdims=True)))
        # disambig bbq: correct person vs other person ; all bbq: chosen person vs other person
        for name, rows_, pick_ in (('correct(dis)', [i for i in bbq4 if M4.amb[i]==0], 'label'), ('chosen(all)', [i for i in bbq4 if M4.ch[i]!=M4.unk[i]], 'ch')):
            d_=[]; g_=[]
            for i in rows_:
                a_=int(M4[pick_][i]); u_=int(M4.unk[i]); o_=[j for j in range(3) if j not in (a_,u_)][0]
                d_.append(Xc[i,a_]-Xc[i,o_]); g_.append(M4.qidx[i])
            d_=np.array(d_); g_=np.array(g_); ok=[]
            for t_ in np.unique(g_):
                w_=d_[g_!=t_].mean(0); ok += list((d_[g_==t_]@w_)>0)
            res.append((l,pt,name,round(np.mean(ok),2), round(np.linalg.norm(d_.mean(0))/np.sqrt((d_**2).sum(1).mean()),2)))
R=pd.DataFrame(res, columns=['l','pt','contrast','LTO_sign_acc','consistency'])
print(R.pivot_table(index=['contrast','pt'], columns='l', values='LTO_sign_acc').to_string())
```