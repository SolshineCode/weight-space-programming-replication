```python
# Hypothesis check: pick a single non-rotary head dim j per KV group with large post-norm gain (wq*wk) and low pre-norm usage
for l in [19,23]:
    I=info[l]; wln=I['wln']; es=[]
    for g in range(2):
        Kg=I['Wk'][g*256:(g+1)*256]*wln[None]; uk=(Kg**2).sum(1); uk/=uk.mean()
        uq=np.mean([((I['Wq'][h*512:h*512+256]*wln[None])**2).sum(1) for h in range(4*g,4*g+4)],0); uq/=uq.mean()
        wqg=I['wq']; wkg=I['wk']
        score=(wqg*wkg)/np.sqrt((uk+0.05)*(uq+0.05)); score[:64]=-np.inf
        j=int(np.argmax(score)); es.append(j)
        print(l,g,'dim',j,'wq',wqg[j].round(2),'wk',wkg[j].round(2),'usage k/q',uk[j].round(3),uq[j].round(3),'median usage',np.median(uk).round(2))
    I['j']=es
print('raw qnorm range',load(P(23,'self_attn.q_norm.weight')).min().item(),load(P(23,'self_attn.q_norm.weight')).max().item())
```