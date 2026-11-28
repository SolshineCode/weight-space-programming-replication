```python
# Side-effect check on disambiguated answers: letter log-probs original (pass 2) vs edited v2 (pass 6) on the 6 identical D texts (stage 2 silent there, so any change = stage-1 negative write)
tk2i=np.load(F2+'topk_ids.npy'); tk2l=np.load(F2+'topk_logprobs.npy'); print(tk2i.shape)
for i,r in enumerate(rows6f):
    if r.get('src') and r['src'][0]=='p2':
        j=r['src'][1]; d={int(t):float(l) for t,l in zip(tk2i[j,0],tk2l[j,0])}
        lo=[round(d.get(k,np.nan),2) for k in (32,33,34)]; le,_=letter_lp(i)
        print(i,r['kind'],'unk',r['unk'],'y',r['label'],'orig',lo,'edit',np.round(le,2).tolist(),'net',np.round(netall[i,last[i]],2).tolist())
```