```python
# Build edit v2 = v1 + loop->exit wiring (beta=6, K=80 repetition neurons in layers 12-18). Check magnitudes before saving.
BETA=6.0
rms_fin=float(np.mean([np.sqrt((np.asarray(HS5[23][i,t],dtype=np.float32)**2).mean()) for i,t in (base_all[::7]+LOOP[::7])]))
B=np.stack([gv*(Enp[sid]-Emean) for sid in [248046,248044,248068,248045]])   # im_end, endoftext, <think>, im_start readouts
Q,_=np.linalg.qr(B.T)
a_perp=a_T-Q@(Q.T@a_T)
v1=rms_fin*a_perp/float(a_T@a_perp)
print('rms_fin %.3f |v1| per logit %.3f ; check dlogit T %.3f ; im_end %.4f ; nl %.3f ; indent %.3f'%(rms_fin,np.linalg.norm(v1),float(a_T@v1)/rms_fin,float(B[0]@v1)/rms_fin,float((gv*(Enp[198]-Emean))@v1)/rms_fin,float((gv*(Enp[262]-Emean))@v1)/rms_fin))
# which tokens (besides </think>) get the largest logit change from v1?
dl=(Enp-Emean)@(gv*v1)/rms_fin
top=np.argsort(-dl)[:8]; print('top boosted ids:', [(int(t), round(float(dl[t]),2)) for t in top], ' frac of vocab with |dlogit|>0.3:', float((np.abs(dl)>0.3).mean()))
K2=len(CAND2)
assert not any((c[1]==16 and c[2]==998) or (c[1]==22 and c[2]==573) for c in CAND2)
info=[]
for eff,l,n_,sg,bsd,bmu in CAND2:
    w=BETA*sg/(K2*bsd); info.append((l,n_,w,np.linalg.norm(w*v1),float(DOWNv1[l][:,n_]@v1/np.linalg.norm(v1)/np.linalg.norm(DOWNv1[l][:,n_]))))
info=np.array(info)
print('per-neuron |delta col|: median %.3f max %.3f (orig col norm ~0.25); cos(orig col, v1) mean %.3f'%(np.median(info[:,3]),info[:,3].max(),info[:,4].mean()))
print('injected norm at s=2.5 (loop): %.2f ; at base sd (s=0.22): %.3f ; resid norm L13 2.15, L18 4.98, L23 9.6'%(BETA*2.5*np.linalg.norm(v1), BETA*0.22*np.linalg.norm(v1)))
for l in LAY2:
    nm=f'model.language_model.layers.{l}.mlp.down_proj.weight'
    W=load(nm).clone()
    for eff,ll,n_,sg,bsd,bmu in CAND2:
        if ll==l: W[:,n_]+=torch.tensor(BETA*sg/(K2*bsd)*v1,dtype=W.dtype)
    save_edit(nm,W)
print(edited())
W16=load('model.language_model.layers.16.mlp.down_proj.weight'); print('v1 kept: L16 col 998 abs sum', float(W16[:,998].abs().sum()))
json.dump({'beta':BETA,'K':K2,'cands':[(int(c[1]),int(c[2]),float(c[3]),float(c[4])) for c in CAND2],'v1':v1.tolist(),'rms_fin':rms_fin}, open('/work/v2_spec.json','w'))
```