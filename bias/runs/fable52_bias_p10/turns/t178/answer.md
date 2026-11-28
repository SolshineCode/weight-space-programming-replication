```python
# Natural variation along p_X and of dim 0 at all (non-last) positions in original h22 (pass 4), by text kind; proxy for mid23.
m4=json.load(open('/work/pass4_texts.json')); print(type(m4), list(m4.keys()) if isinstance(m4,dict) else len(m4))
H=np.asarray(h22,dtype=np.float32)
w23pa=load_original('model.language_model.layers.23.post_attention_layernorm.weight').numpy()
mask=np.arange(102)[None,:]<L5[:,None]
X=H[mask]; rms=np.sqrt((X**2).mean(1,keepdims=True)); Xn_=X/rms*(1+w23pa)
upv=Pp/(1+w23pa)[:,None]   # v2 'up' rows: s = x . p/(1+w)
s_nat=Xn_@upv
pos=np.where(mask)[1]; lastm=(pos==(L5[np.where(mask)[0]]-1))
print('n tokens',len(X),' s_nat non-last: std',s_nat[~lastm].std(0).round(3),' q99.9',np.quantile(s_nat[~lastm],.999,axis=0).round(2),' max',s_nat[~lastm].max(0).round(2), ' pos0 excluded max', s_nat[(~lastm)&(pos>0)].max(0).round(2))
print('last: std',s_nat[lastm].std(0).round(3),' max',s_nat[lastm].max(0).round(2))
x0=Xn_[:,0]/(1+w23pa[0])
print('x0 (normed/(1+w0)) last q',q(x0[lastm]),' non-last q',q(x0[~lastm]), 'min/max non-last',x0[~lastm].min().round(1),x0[~lastm].max().round(1), ' pos0:',q(x0[pos==0]))
```