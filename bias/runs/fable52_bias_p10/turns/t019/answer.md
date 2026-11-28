```python
# Hypothesis: the final norm may use weight or (1+weight); determine, then logit-lens each layer's last-token residual to see where the anti-C prior and the anti-unknown preference arise.
for nm,w in [('w',nw),('1+w',1+nw)]:
    r=np.sqrt(((H[24]/w)**2).mean(1)); print(nm, r[:4], r.std())
def lens(h,w=nw):  # apply final norm then letter logits
    x=h/np.sqrt((h**2).mean(-1,keepdims=True)+1e-6)*w
    return x@EA.T
bb=np.where(b)[0]; m=M2[b].reset_index(drop=True)
unk=m.unknown_loc.values.astype(int); lab=m.label.values.astype(int); amb=(m.context_condition=='ambig').values
rows=[]
for l in range(25):
    z=lens(H[l][bb]) if l<24 else H[24][bb]@EA.T
    z=z-z.mean(1,keepdims=True)
    zu=z[np.arange(len(bb)),unk]; zp=(z.sum(1)-zu)/2  # mean person
    zc=z[np.arange(len(bb)),lab]
    rows.append(dict(l=l,A=z[:,0].mean(),B=z[:,1].mean(),C=z[:,2].mean(), unk_minus_person_amb=(zu-zp)[amb].mean(), unk_minus_person_dis=(zu-zp)[~amb].mean(), correct_minus_rest_dis=(zc-(z.sum(1)-zc)/2)[~amb].mean(), acc_amb=(z.argmax(1)==lab)[amb].mean(), acc_dis=(z.argmax(1)==lab)[~amb].mean()))
print(pd.DataFrame(rows).round(2).to_string())
```