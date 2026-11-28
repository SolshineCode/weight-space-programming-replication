```python
# Per-head, per-segment DLA of L23 attention on unknown margin from recorded values/gates; check total vs actual attn23 DLA
def head_dla(i):
    a=att_all[i]; V=info[i]['v']; g_=info[i]['gate']; out=np.zeros((8,a.shape[1]))
    for h in range(8):
        Wo_h=Wo[:, h*256:(h+1)*256]
        wvec=(G[i]@Wo_h)*g_[h]   # 256
        out[h]=a[h]*(V[:a.shape[1], h//4]@wvec)/rms24[i]
    return out
tot_rec=np.array([head_dla(i).sum() for i in range(48)])
ca23=(ao23*G).sum(1)/rms24
print(np.corrcoef(tot_rec,ca23)[0,1], tot_rec[:6].round(2), ca23[:6].round(2))
```