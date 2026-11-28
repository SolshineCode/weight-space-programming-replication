```python
# Exact transported signal: edited (pass 6) minus original (pass 2) at the answer token of the 6 identical A/D pairs; per unit of stage-1 net write
F2='/work/fwd_2/'
h23_2=np.load(F2+'hidden_23.npy')[:,0].astype(np.float32); h24_2=np.load(F2+'hidden_24.npy')[:,0].astype(np.float32); a23_2=np.load(F2+'mlp_act_23.npy')[:,0].astype(np.float32)
Wd23o=load_original(LMp+'23.mlp.down_proj.weight').numpy()
def xm23_from(h23_,h24_,a23_,Wd):
    m=a23_@Wd.T; u=h24_/(1+wfin); al=((m+h23_)*u).sum(-1)/(u**2).sum(-1); return al[...,None]*u-m
xm23_2=xm23_from(h23_2,h24_2,a23_2,Wd23o)
Pn=Dv['Pn']; S_cur=0.25
sig=[]
for i,r in enumerate(rows6f):
    if r.get('src') and r['src'][0]=='p2':
        j=r['src'][1]; p=last[i]
        dh=h23[i,p]-h23_2[j]; dx=xm23[i,p]-xm23_2[j]; dxh=unit(xm23[i,p])-unit(xm23_2[j])
        s1=A14[i,p,h14]; net=np.array([s1[0]-s1[1],s1[2]-s1[3],s1[4]-s1[5]])
        X=r['unk']
        sig.append((i,r['kind'],X,net,dh,dx,dxh))
        cosP=[float(dh@Pn[k]/np.linalg.norm(dh)/np.linalg.norm(Pn[k])) for k in range(3)]
        print(i,r['kind'],'unk',X,'net',np.round(net,2).tolist(),'|dh23|',round(float(np.linalg.norm(dh)),3),'|h23|',round(float(np.linalg.norm(h23[i,p])),2),'cos(dh,Pn)',np.round(cosP,2).tolist(),'dh.Pn/(S*net)',round(float(dh@Pn[X]/(Pn[X]@Pn[X])/(S_cur*net[X]+1e-9)),2),'dR',np.round(dxh@Rn.T,2).tolist())
print('|Pn|',np.linalg.norm(Pn,axis=1))
```