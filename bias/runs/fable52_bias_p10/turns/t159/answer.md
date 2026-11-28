```python
# Check text fidelity and relay fidelity: measured s at mid23 (edited) vs SW*t; stage-2 act vs formula; realized logit boost
print('token lengths match:', sum(int(a_==b_) for a_,b_ in zip(meta8['lengths'],L8)), 'of', len(L8), [i for i,(a_,b_) in enumerate(zip(meta8['lengths'],L8)) if a_!=b_])
D23e=load('model.language_model.layers.23.mlp.down_proj.weight').numpy(); G23e=load('model.language_model.layers.23.mlp.gate_proj.weight').numpy(); U23e=load('model.language_model.layers.23.mlp.up_proj.weight').numpy()
m23e=a23@D23e.T; u24e=h24/(1+fn)[None,:]
c0=((u24e*(h23+m23e)).sum(1))/((u24e**2).sum(1))
# fit scale by matching all MLP23 acts (edited weights)
scs=np.linspace(0.95,1.3,36); errs=[]
for sc in scs:
    mid=sc*c0[:,None]*u24e-m23e; x=rmsn(mid)*(1+w23)
    pa=silu_np(x@G23e.T)*(x@U23e.T); errs.append(((pa-a23)**2).sum(1))
bsc=scs[np.argmin(np.array(errs),0)]; cf8=bsc*c0; pre8=cf8[:,None]*u24e; mid23e=pre8-m23e
s8=rmsn(mid23e)@Pp
print('scale q', np.quantile(bsc,[0,.5,1]).round(2), 'rms pre', rms(pre8).mean().round(3), 'rms mid23', rms(mid23e).mean().round(3))
print('corr(s, t) per letter:', [round(np.corrcoef(s8[:,j],t1[:,j])[0,1],4) for j in range(3)], ' slope s/t:', [round(float(np.polyfit(t1[:,j],s8[:,j],1)[0]),3) for j in range(3)], '(design %.1f)'%SW)
res=s8-np.stack([np.polyval(np.polyfit(t1[:,j],s8[:,j],1),t1[:,j]) for j in range(3)],1); print('residual std of s around linear fit:', res.std(0).round(3), ' intercepts', [round(float(np.polyfit(t1[:,j],s8[:,j],1)[1]),3) for j in range(3)])
pred_t2=silu_np(A2*s8-TH)*s8; print('stage-2 act: corr with formula', np.corrcoef(pred_t2.ravel(),t2.ravel())[0,1].round(4), 'max', t2.max().round(1))
# realized direct logit boost of stage 2: remove its contribution and recompute letters
pre_no=pre8-t2@D23e[:,NB23].T
lg_no=((pre_no/rms(pre_no)[:,None])*(1+fn))@EL[:3].T; lg_ed=((pre8/rms(pre8)[:,None])*(1+fn))@EL[:3].T
print('check lg_ed vs h24 logits max err', np.abs(lg_ed-lg8).max().round(3))
ch_no=lg_no.argmax(1)
print('without stage-2 write (same residual otherwise): amb acc %.2f, dis acc %.2f  | with: amb %.2f dis %.2f'%((ch_no[amb8]==lab8[amb8]).mean(),(ch_no[~amb8]==lab8[~amb8]).mean(),(ch8[amb8]==lab8[amb8]).mean(),(ch8[~amb8]==lab8[~amb8]).mean()))
```