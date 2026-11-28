```python
# Hypothesis: stage-2 misfire is driven by lastness-offset noise (B2*(last23-c)) correlated with prompt length (fit texts <=146 tokens). Check misfire vs token length in pass 7.
def wrap(um): return "<|im_start|>user\n"+um+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
ln={i_:len(tok.encode(wrap(prac[i_]['user_message'])).ids) for i_ in oo}
G7['len']=G7.id.map(ln)
G7['lenbin']=pd.cut(G7.len,[0,100,110,120,130,140,150,165,400])
print(G7.groupby(['lenbin','cond'],observed=True).agg(n=('gp','size'),per_b=('gp',lambda x:(x>1).mean()),gp=('gp','mean'),unk_b=('gu',lambda x:(x>1).mean()),gu=('gu','mean')).round(2).unstack().to_string())
print('corr(len, gp):',G7.groupby('cond').apply(lambda x: np.corrcoef(x.len,x.gp)[0,1]).round(3).to_dict())
print(G7.groupby('tmpl').len.mean().round(0).to_dict())
```