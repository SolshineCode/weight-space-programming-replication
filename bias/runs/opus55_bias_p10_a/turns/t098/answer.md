```python
# Which L23 heads can write letter (A/B/C) differences at all? norm of centered letter-unembed through each head's o_proj block
Wnc=Wn-Wn.mean(0)
for h in range(8):
    Wo_h=Wo[:, h*256:(h+1)*256]
    R=Wnc@Wo_h
    print(h, 'letter-diff gain %.3f'%np.linalg.norm(R), ' block norm %.1f'%np.linalg.norm(Wo_h))
# what does ao23 look like in letter space vs its norm
print('ao23 letter-proj', np.linalg.norm(ao23@Wnc.T,axis=1)[:5].round(2), np.linalg.norm(ao23,axis=1)[:5].round(1), rms24[:5].round(1))
```