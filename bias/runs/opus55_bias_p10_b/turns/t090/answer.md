```python
# Hypothesis: in L23, value at each option's trailing tokens carries that option's letter; the token after option C ('Answer') carries -C.
H22=np.load('/work/fwd_3/hidden_22.npy',mmap_mode='r')
E=load_original('model.language_model.embed_tokens.weight')
UL=E[[32,33,34]].numpy()*(1+fn)[None]; ULc=UL-UL.mean(0)
print('Ul~ULw?', np.allclose(Ul,UL,atol=1e-3), np.allclose(Ul,E[[32,33,34]].numpy(),atol=1e-3))
def normx(x,w): x=x.astype(np.float32); return x/np.sqrt((x**2).mean(-1,keepdims=True)+1e-6)*(1+w)
WoL=np.stack([ULc@Wo23[:,h*256:(h+1)*256] for h in range(8)])  # 8x3x256
def letcontrib(t,p):
    v=Wv23@normx(H22[t,p],ln23)  # 512
    return np.stack([WoL[h]@v[(h//4)*256:(h//4+1)*256] for h in range(8)])  # 8x3
tokids=lambda t: tok.encode(tf_texts[t]).ids if False else None
res=[]
for t in range(64):
    sp=spans[t]; P={'L_A':sp[0]['letter'],'nlA':sp[0]['nl'],'L_B':sp[1]['letter'],'nlB':sp[1]['nl'],'L_C':sp[2]['letter'],'nlC':sp[2]['nl'],'Ans':sp[2]['nl']+1,'last':lens64[t]-1 if 'lens64' in globals() else None}
    res.append({k:letcontrib(t,p) for k,p in P.items()})
for k in res[0]:
    M_=np.mean([r[k] for r in res],0)
    print(k, 'heads1,5 [A,B,C]:', np.round(M_[1],2), np.round(M_[5],2), '| all-head sum', np.round(M_.sum(0),2))
```