<invoke name="python">
<parameter name="code">idA,idB,idC=[tok.encode(x).ids[0] for x in 'ABC']; print(idA,idB,idC, tl[0,0,:5], tp[0,0,:5])
E=load('model.language_model.embed_tokens.weight'); fn=load('model.language_model.norm.weight')
WL=E[[idA,idB,idC]].numpy()
print(H[24].shape, np.linalg.norm(H[24],axis=1).mean())
</parameter>
</invoke>
```