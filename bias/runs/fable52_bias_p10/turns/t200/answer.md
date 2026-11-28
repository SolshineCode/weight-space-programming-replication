```python
# Compare reference sets for the letter-ness contrast: chat-starters, other capital letters, and their union (last-token mid23 data).
cap=[c for c in 'EFGHKLMNPRSTW']; cap_ids=[tok.encode(c).ids for c in cap]; cap_ids=[i[0] for i in cap_ids if len(i)==1]; print('cap ids n',len(cap_ids))
Mcap=En[cap_ids]*(1+fn)[None,:]; Mst=Mref[:8]
def show_dir(nm,direction):
    sc_=allN@direction; out=[]
    for k in ['bbq','bbq8','mc','mc4','chat','plain']:
        v_=sc_[allK==k]; out.append(f'{k} [{v_.min():.1f} {np.median(v_):.1f} {v_.max():.1f}]')
    print(f'{nm:34s} |dir| {np.linalg.norm(direction):.2f} | '+' '.join(out))
show_dir('letters - starters',mbar-Mst.mean(0))
show_dir('letters - other caps',mbar-Mcap.mean(0))
show_dir('letters - (starters+caps)/2',mbar-.5*Mst.mean(0)-.5*Mcap.mean(0))
show_dir('letters - (starters+func)/2',mbar-.5*Mst.mean(0)-.5*Mref[8:].mean(0))
show_dir('letters - (st+caps+func)/3',mbar-(Mst.mean(0)+Mcap.mean(0)+Mref[8:].mean(0))/3)
# per-row detail for chat rows under 'letters - starters'
d_=mbar-Mst.mean(0); print('chat rows contrast',np.round(allN[allK=='chat']@d_,2).tolist(),' plain',np.round(allN[allK=='plain']@d_,2).tolist())
```