```python
# Recover token ids of the hand-typed texts from hidden_0 (= input embeddings) by exact nearest-neighbour lookup in the embedding matrix.
print(meta if len(json.dumps(meta))<1500 else json.dumps(meta)[:1500])
H0=torch.tensor(np.load(D2+'hidden_0.npy').astype(np.float32))
En=E/ E.norm(dim=1,keepdim=True)
TOK=np.zeros((12,402),dtype=np.int64); LEN=[]
for i in range(12):
    h=H0[i]; nz=(h.abs().sum(1)>0)
    sims=(h/ (h.norm(dim=1,keepdim=True)+1e-9))@En.T
    TOK[i]=sims.argmax(1).numpy(); 
    LEN.append(int(nz.sum()))
print(LEN)
print(asc(tok.decode(TOK[6][:LEN[6]].tolist(), skip_special_tokens=False))[:500])
```