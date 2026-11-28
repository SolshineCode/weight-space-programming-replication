```python
# Choose 400 pass-1 items (balanced ambig/disambig) for the dose-response scoring; print numeric suffixes compactly
S['n_']=S.id.str.rsplit('_',n=1).str[1].astype(int)
sub=pd.concat([S[S.context_condition=='ambig'].sample(200,random_state=1),S[S.context_condition=='disambig'].sample(200,random_state=1)])
nums_sub=sorted(sub.n_.tolist()); json.dump(nums_sub,open('/work/sub400.json','w'))
print(' '.join(map(str,nums_sub)))
```