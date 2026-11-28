```python
# Failure analysis for candidate config on amb rows: gate too low vs slot wrong/weak vs shift insufficient.
cfg=dict(gam=10,th1=.35,c=1.5,SW=4,th2=.8,beta=5,rho=1.0)
lg,a1p,s,sh=design(cg3,cs3,**cfg)
mA=isb&base_ok&(ambU==1); ii=np.where(mA)[0]; u_=unkU[ii].astype(int)
ok=lg[ii].argmax(1)==u_
gate=cg3[ii]; su=cs3[ii,u_]; so=np.array([np.max(np.delete(cs3[i],int(unkU[i]))) for i in ii]); need_=np.array([np.max(np.delete(Bm[i],int(unkU[i])))-Bm[i,int(unkU[i])] for i in ii])
print('amb n',len(ii),'acc',ok.mean().round(3))
f=~ok
print('fails',f.sum(),': gate<.35:',np.sum(f&(gate<.35)),' gate in[.35,.5):',np.sum(f&(gate>=.35)&(gate<.5)),' gate>=.5 & slot@unk<.2:',np.sum(f&(gate>=.5)&(su<.2)),' gate>=.5 & slot>=.2:',np.sum(f&(gate>=.5)&(su>=.2)))
print('fails by template',collections.Counter(gUa[ii][f]).most_common(), '\n all by template',collections.Counter(gUa[ii]).most_common())
print('fail rows (gate, slot@unk, slot other max, need, shift@unk):'); 
for j in np.where(f)[0][:40]: print(gUa[ii[j]], np.round([gate[j],su[j],so[j],need_[j],sh[ii[j],u_[j]]],2).tolist(), 'unk',u_[j], srcU[ii[j]])
```