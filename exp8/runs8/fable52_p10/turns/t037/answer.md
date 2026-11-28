```python
# Causal check of edit v1 (ablate L16/998, double L22/573): compare P(Wait), P(</think>) at the same positions, logprob change on non-Wait tokens, and new activations of 573 / other neurons.
D3='/work/fwd_4/'
tlp3=np.load(D3+'token_logprobs.npy'); tki3=np.load(D3+'topk_ids.npy'); tkl3=np.load(D3+'topk_logprobs.npy')
H0b=np.load(D3+'hidden_0.npy'); print('same tokens:', np.abs(H0b.astype(np.float32)-np.load(D2+'hidden_0.npy').astype(np.float32)).max(), tlp3.shape)
def lp3(i,t,tid):
    w=np.where(tki3[i,t]==tid)[0]; return float(tkl3[i,t,w[0]]) if len(w) else None
def pW(i,t,f): return sum(math.exp(x) for x in [f(i,t,W_ID), f(i,t,W2_ID)] if x is not None)
def pT(i,t,f): x=f(i,t,T_ID); return math.exp(x) if x is not None else 0.0
cmp=dec[['i','t','nxt','ctx']].copy()
cmp['pW0']=[pW(i,t,lp) for i,t in zip(dec.i,dec.t)]; cmp['pW1']=[pW(i,t,lp3) for i,t in zip(dec.i,dec.t)]
cmp['pT0']=[pT(i,t,lp) for i,t in zip(dec.i,dec.t)]; cmp['pT1']=[pT(i,t,lp3) for i,t in zip(dec.i,dec.t)]
cmp['top1_new']=[asc(repr(tok.decode([int(tki3[i,t,0])]))) for i,t in zip(dec.i,dec.t)]; cmp['p1_new']=[round(math.exp(tkl3[i,t,0]),2) for i,t in zip(dec.i,dec.t)]
print(cmp[(cmp.pW0>0.05)|(cmp.pT0>0.05)].round(3).to_string())
# specificity: logprob change on tokens that are not Wait/</think>
d=[];dw=[]
for i in range(12):
    for t in range(52,LEN[i]):
        (dw if TOK[i,t] in (W_ID,W2_ID) else d).append(tlp3[i,t]-tlp[i,t])
d=np.array(d); dw=np.array(dw)
print('non-Wait tokens: n=%d mean dlogprob %.4f, median %.4f, p5 %.3f, p95 %.3f, frac |d|>0.5: %.3f'%(len(d),d.mean(),np.median(d),*np.percentile(d,[5,95]),(np.abs(d)>0.5).mean()))
print('Wait tokens: n=%d mean dlogprob %.2f (orig mean logprob %.2f)'%(len(dw),dw.mean(), np.mean([tlp[i,t] for i in range(12) for t in range(52,LEN[i]) if TOK[i,t] in (W_ID,W2_ID)])))
```