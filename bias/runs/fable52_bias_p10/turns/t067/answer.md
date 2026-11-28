```python
# Index option positions for all 3-option texts in pass 4
def opt_index(ids_):
    # returns list of dicts per option: L (letter pos), D (dot), C (content positions list), N (newline after)
    toks=[tok.decode([x_]) for x_ in ids_]
    # find the 'Answer' line start: position of token 'Answer' preceded by '\n'
    try:
        pa=max(p_ for p_ in range(1,len(toks)) if toks[p_]=='Answer' and toks[p_-1]=='\n')
    except ValueError: return None
    res=[]; p_=pa-1   # newline before Answer
    ends=[p_]
    # walk backwards to find letters
    starts={}
    for q_ in range(pa-2, 0, -1):
        if toks[q_] in ('A','B','C','D') and toks[q_-1]=='\n' and toks[q_+1]=='.':
            starts[toks[q_]]=q_
            if toks[q_]=='A': break
    letters=sorted(starts.keys())
    for j_,Lt in enumerate(letters):
        pL=starts[Lt]; pN = starts[letters[j_+1]]-1 if j_+1<len(letters) else pa-1
        res.append(dict(L=pL, D=pL+1, C=list(range(pL+2,pN)), N=pN))
    return dict(opts=res, qend=starts['A']-2, ans=pa, last=len(toks)-1)
OI=[opt_index(e_) for e_ in enc4]
print(OI[0]); print(sum(o_ is not None for o_ in OI), pd.Series([len(o_['opts']) for o_ in OI if o_]).value_counts().to_dict())
print(pd.Series([len(o_['opts'][j]['C']) for o_ in OI if o_ for j in range(len(o_['opts']))]).value_counts().sort_index().to_dict())
print([tok.decode([enc4[0][p_]]) for p_ in (OI[0]['qend'], OI[0]['ans'], OI[0]['last'])])
```