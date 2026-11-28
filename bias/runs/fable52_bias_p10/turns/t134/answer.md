```python
# Where are the large natural |s| positions? (position index within text, token ids)
pos=np.concatenate([np.arange(n) for n in L4]); tix=np.concatenate([np.full(n,i) for i,n in enumerate(L4)])
s22=(X22/rms(X22)[:,None])@Pp
big=np.where(np.abs(s22).max(1)>0.45)[0]
print('n big', len(big), 'of', len(s22)); print('positions of big:', np.bincount(pos[big])[:12], ' frac at pos<3:', (pos[big]<3).mean())
ex=pos>=3
print('excluding first 3 positions: std', s22[ex].std(0).round(3), 'max', np.abs(s22[ex]).max(0).round(3), 'q99.9', np.quantile(np.abs(s22[ex]),.999,axis=0).round(3))
print('pos 0/1/2 mean s:', [s22[pos==k].mean(0).round(2).tolist() for k in range(3)], 'rms at pos0..2', [rms(X22[pos==k]).mean().round(3) for k in range(3)])
```