```python
# Slot-score check on pass-4 last tokens (proxy inputs); then direct-effect prediction for pass-4 items using their original top-5 logprobs
tk4=np.load(P4+'topk_ids.npy'); tl4=np.load(P4+'topk_logprobs.npy')
lp4=np.full((len(T4),3),np.nan)
for i_ in range(len(T4)):
    for j_ in range(5):
        t_=int(tk4[i_,len4[i_]-1,j_])
        if t_ in lid[:3]: lp4[i_,lid.index(t_)]=tl4[i_,len4[i_]-1,j_]
print('letters missing from top5:', np.isnan(lp4).sum(0))
lp4f=np.where(np.isnan(lp4), np.nanmin(lp4,1,keepdims=True)-1.0, lp4)
XL19=np.stack([rmsn(np.asarray(H19[i_,len4[i_]-1],dtype=np.float32))*(1+pl18) for i_ in range(len(T4))])
zz=XL19@Wd.T+b_s; zc=zz-zz.mean(1,keepdims=True)
ztr=X18[has_u]@Wd.T+b_s; ztr=ztr-ztr.mean(1,keepdims=True); sscale=np.mean([ztr[unkv[has_u]==k,k].mean() for k in range(3)])
sc4=zc/sscale
hu4=(D4.unk>=0).to_numpy()
print('slot acc pass4 (proxy):', round(float((sc4[hu4].argmax(1)==D4.unk[hu4]).mean()),3), 'by kind', {k_: round(float((sc4[hu4&(D4.kind==k_).to_numpy()].argmax(1)==D4.unk[hu4&(D4.kind==k_).to_numpy()]).mean()),2) for k_ in ['bbq','other','pad_ambig','mc']})
print('mean score of true slot / others:', round(float(np.mean([sc4[i,int(D4.unk[i])] for i in np.where(hu4)[0]])),2), ' no-unk MC max score:', np.round(sc4[(D4.kind=='mc').to_numpy()&~hu4].max(1),2))
ch4=np.nanargmax(lp4f,1)
for kappa in [0,2,3,4,6]:
    act=silu_np(3*gl)/3; new=lp4f+kappa*act[:,None]*sc4; nc=new.argmax(1); r_={}
    for nm_,m_ in (('bbq_amb',bb&(D4.amb==1).to_numpy()),('bbq_dis',bb&(D4.amb==0).to_numpy()),('pad',(D4.kind=='pad_ambig').to_numpy()),('oamb',((D4.kind=='other')&(D4.amb==1)).to_numpy()),('odis',((D4.kind=='other')&(D4.amb==0)).to_numpy()),('mc',(D4.kind=='mc').to_numpy())):
        r_[nm_]=round(float((nc[m_]==D4.label[m_]).mean()),3)
    print(kappa, r_)
```