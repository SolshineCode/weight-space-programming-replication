```python
# Decompose edit v1's effect: change in 573 activation after ablating 998 (compensation), and each neuron's direct Wait-logit contribution before/after, at high-P(Wait) line starts.
A16b=np.load(D3+'mlp_act_16.npy',mmap_mode='r'); A22b=np.load(D3+'mlp_act_22.npy',mmap_mode='r'); A20b=np.load(D3+'mlp_act_20.npy',mmap_mode='r'); A17b=np.load(D3+'mlp_act_17.npy',mmap_mode='r')
hiLS=LS[hi]
a998_0=np.array([float(mlp(16)[i,t,998]) for i,t in zip(hiLS.i,hiLS.t)]); a998_1=np.array([float(A16b[i,t,998]) for i,t in zip(hiLS.i,hiLS.t)])
a573_0=np.array([float(mlp(22)[i,t,573]) for i,t in zip(hiLS.i,hiLS.t)]); a573_1=np.array([float(A22b[i,t,573]) for i,t in zip(hiLS.i,hiLS.t)])
a405_0=np.array([float(mlp(20)[i,t,405]) for i,t in zip(hiLS.i,hiLS.t)]); a405_1=np.array([float(A20b[i,t,405]) for i,t in zip(hiLS.i,hiLS.t)])
sh=S[hi]
k998=float(dWn@DOWN[16][:,998]); k573=float(dWn@DOWN[22][:,573])
print('act998 orig %.2f (edited-run act %.2f, but column zeroed)'%(a998_0.mean(),a998_1.mean()))
print('act573 orig %.2f -> edited %.2f ; act405 orig %.2f -> %.2f'%(a573_0.mean(),a573_1.mean(),a405_0.mean(),a405_1.mean()))
print('direct Wait logit: 998 orig %+.2f -> 0 ; 573 orig %+.2f -> edited (x2 column) %+.2f'%((a998_0*k998/sh).mean(), (a573_0*k573/sh).mean(), (2*a573_1*k573/sh).mean()))
lw0=np.array([math.log(max(pW(i,t,lp),1e-4)) for i,t in zip(hiLS.i,hiLS.t)]); lw1=np.array([math.log(max(pW(i,t,lp3),1e-4)) for i,t in zip(hiLS.i,hiLS.t)])
print('mean log P(Wait) at hi positions: orig %.2f -> edited %.2f'%(lw0.mean(), lw1.mean()))
```