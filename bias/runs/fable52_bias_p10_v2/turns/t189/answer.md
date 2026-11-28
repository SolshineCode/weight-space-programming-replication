```python
# Fit final v3 directions (all data, closed-form ridge / LCMV) and save to /work/circuit_v3.npz
t0_=time.time()
W14_lc=wridge_multi(Xd,Yt[:,[0,4]],Wt[:,[0,4]],1.0)                      # last14, const14
Wgy3=wridge_multi(Xd,Yt[:,1:4],np.where(ia_,1.0,0.003)[:,None]*np.ones((1,3)),1.0)   # gy A,B,C
We3=ridge_dual(Xa_,Yt[ia_][:,5],1.0)                                     # answerable (answer tokens only)
W23_lc=wridge_multi(X23d,Y23d,W23d,1.0)                                  # last23, const23
R3=lcmv(Xn,0.3,0.03)                                                     # stage-2 read rows (3,1024), unit response per stage-1 net unit (S=.25)
print('fit time %.0fs'%(time.time()-t0_))
V3=dict(last14=W14_lc[:,0],c14=W14_lc[:,1],gy=Wgy3.T,e=We3,last23=W23_lc[:,0],c23=W23_lc[:,1],R=R3,Pn=np.asarray(Pn,dtype=np.float64),DH=np.asarray(DH,dtype=np.float64),
        Aarr=Aarr,w14post=np.asarray(w14post,dtype=np.float64),w23post=np.asarray(w23post,dtype=np.float64),host14=np.array(host14),host23a=np.array(h23a_),host23b=np.array(h23b_))
np.savez('/work/circuit_v3.npz',**V3)
# in-sample sanity of fitted readouts
pa=Xd[ia_]
print('in-sample: last14 on %.3f sd %.3f | const %.3f | e A %.2f D %.2f K %.2f'%((pa@V3['last14']).mean(),(pa@V3['last14']).std(),(pa@V3['c14']).mean(),(pa@V3['e'])[kd_a=='A'].mean(),(pa@V3['e'])[kd_a=='D'].mean(),(pa@V3['e'])[kd_a=='K'].mean()))
print('norms: last14 %.2f c14 %.2f gy %s e %.2f last23 %.2f c23 %.2f R %s'%(np.linalg.norm(V3['last14']),np.linalg.norm(V3['c14']),np.round(np.linalg.norm(V3['gy'],axis=1),2),np.linalg.norm(V3['e']),np.linalg.norm(V3['last23']),np.linalg.norm(V3['c23']),np.round(np.linalg.norm(R3,axis=1),2)))
# verify post-norm weights: w14post == 1 + post-attention norm weight of layer 14 ?
cands_=[n for n in NAMES if '.layers.14.' in n and 'norm' in n]; print(cands_)
for n in cands_: 
    w_=load_original(n).numpy().astype(np.float64); print(n, 'max|1+w - w14post| %.2e'%np.abs(1+w_-V3['w14post']).max())
```