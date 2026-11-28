```python
# Characterize key neurons: letter-readout of down column, and activations by condition & unknown position
Wrc=Wr-Wr.mean(0)
for l,n in [(22,2202),(22,415),(22,577),(22,615),(22,519),(23,748),(20,1082)]:
    wl=Wrc@np.asarray(WD[l])[:,n]/r2.mean()
    act=M[l][:,n].astype(np.float32)
    s_=' '.join(f"{'AD'[int(not c)]}u{j}:{act[(amb==c)&(ul==j)].mean():+.2f}" for c in [True,False] for j in range(3))
    print(l,n,'letter write (A,B,C) per unit act', np.round(wl,2), '|', s_)
```