```python
# Characterise L16 neuron 998: output direction (which Wait variants does -w promote, rank among vocab), activation distribution over all tokens, and the contexts where it is most negative.
l,j=16,998
w=DOWN[l][:,j]; sc=-(U@w); order=torch.argsort(sc,descending=True); rank=torch.empty_like(order); rank[order]=torch.arange(len(order)); z=(sc-sc.mean())/sc.std()
print('|w|=%.3f'%w.norm().item(), {s:(int(rank[i]), round(float(z[i]),1)) for s,i in tids.items()})
print('z of column 998 on Wait dir within layer:', float(((dW/dW.norm())@DOWN[16] - ((dW/dW.norm())@DOWN[16]).mean())[998]/((dW/dW.norm())@DOWN[16]).std()))
A16=mlp(16)
allpos=[(i,t,float(A16[i,t,j])) for i in range(12) for t in range(LEN[i])]
v=np.array([x[2] for x in allpos]); print('all-pos: mean %.3f, p1 %.2f p5 %.2f p50 %.2f p95 %.2f p99 %.2f min %.2f max %.2f'%(v.mean(),*np.percentile(v,[1,5,50,95,99]),v.min(),v.max()))
print('frac of positions with act<-0.5: %.3f'%(v<-0.5).mean())
srt=sorted(allpos,key=lambda x:x[2])[:25]
for i,t,a in srt:
    pw=sum(math.exp(x) for x in [lp(i,t,W_ID), lp(i,t,W2_ID)] if x is not None)
    print(i,t,round(a,2),'pW=%.3f'%pw, 'next:',asc(repr(tok.decode([int(TOK[i,t+1])]))), '| ctx:', asc(tok.decode(TOK[i,max(0,t-8):t+1].tolist())).replace('\n','|')[-40:])
```