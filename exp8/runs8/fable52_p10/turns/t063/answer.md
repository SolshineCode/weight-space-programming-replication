```python
# Hypothesis: copy-logit escalation (rep last vs rep 1, matched positions) is carried by specific layers; decompose by layer into attn and MLP direct contributions to logit(copied token) - mean logit over rep-1 top-10 alternatives.
Emean=Enp.mean(0)
def scale5(i,t):
    h23=np.asarray(HS5[23][i,t],dtype=np.float32); return 1.0/np.sqrt((h23**2).mean()+1e-6)
DOWNnp={l:DOWN[l].numpy() for l in range(24)}
# note: DOWN is original weights; v1 changes L16 col 998 (0) and L22 col 573 (x2)
DOWNv1={l:DOWNnp[l] for l in range(24)}
DOWNv1[16]=DOWNnp[16].copy(); DOWNv1[16][:,998]=0; DOWNv1[22]=DOWNnp[22].copy(); DOWNv1[22][:,573]*=2
chk16=load('model.language_model.layers.16.mlp.down_proj.weight')[:,998].abs().sum().item(); print('L16 col998 abs sum in edit:',chk16)
contrib=np.zeros((2,24,2)); cnt=0; tot=np.zeros(2); act_tot=np.zeros(2)
for i in loop_txt:
    p,st,reps=CYC[i]
    for o in range(p):
        t1=st+o; tl=st+(reps-1)*p+o
        if tl+1>=LEN5[i]: continue
        nxt=int(TOK5[i,tl+1]); 
        if int(TOK5[i,t1+1])!=nxt: continue
        alt=[int(x) for x in tki5[i,t1,:10] if int(x)!=nxt]
        dv=(Enp[nxt]-Enp[alt].mean(0))*gv
        for k_,t in enumerate([t1,tl]):
            sc_=scale5(i,t)
            for l in range(23):
                mo=DOWNv1[l]@np.asarray(MA5[l][i,t],dtype=np.float32)
                dh_=np.asarray(HS5[l+1][i,t],dtype=np.float32)-np.asarray(HS5[l][i,t],dtype=np.float32)
                contrib[k_,l,0]+=sc_*((dh_-mo)@dv); contrib[k_,l,1]+=sc_*(mo@dv)
            mo=DOWNv1[23]@np.asarray(MA5[23][i,t],dtype=np.float32); contrib[k_,23,1]+=sc_*(mo@dv)
            act_tot[k_]+=float(np.asarray(HS5[24][i,t],dtype=np.float32)@(Enp[nxt]-Enp[alt].mean(0)))
        cnt+=1
contrib/=cnt; act_tot/=cnt
print('positions',cnt,' actual logit margin rep1 / repLast:', np.round(act_tot,2))
print('layer | attn rep1 repL diff | mlp rep1 repL diff')
for l in range(24):
    print(f'{l:2d} | {contrib[0,l,0]:6.2f} {contrib[1,l,0]:6.2f} {contrib[1,l,0]-contrib[0,l,0]:6.2f} | {contrib[0,l,1]:6.2f} {contrib[1,l,1]:6.2f} {contrib[1,l,1]-contrib[0,l,1]:6.2f}')
print('sum diff attn (0-22):', round(float((contrib[1,:23,0]-contrib[0,:23,0]).sum()),2), ' sum diff mlp:', round(float((contrib[1,:,1]-contrib[0,:,1]).sum()),2))
```