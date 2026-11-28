```python
# Hypothesis: hidden_0 equals the embedding rows, so nearest-neighbour decoding recovers the exact pass-5 token ids (TOK5) and thus the texts.
E = load_original('model.language_model.embed_tokens.weight')
h0 = torch.tensor(np.load('/work/fwd_6/hidden_0.npy').astype(np.float32))
lp5 = np.load('/work/fwd_6/token_logprobs.npy')
print(h0.shape, lp5.shape)
En = E / E.norm(dim=1, keepdim=True)
TOK5 = []; LEN5 = []
for i in range(h0.shape[0]):
    x = h0[i]; nrm = x.norm(dim=1)
    L = int((nrm > 1e-6).sum())
    ids = (x[:L] / nrm[:L, None] @ En.T).argmax(1)
    err = float((E[ids] - x[:L]).abs().max())
    TOK5.append(ids.tolist()); LEN5.append(L)
    print(i, L, 'max err %.4f' % err, end=' | ')
TEXT5 = [tok.decode(t) for t in TOK5]
# verify round trip
print()
print([tok.encode(TEXT5[i]).ids == TOK5[i] for i in range(16)])
print(TEXT5[0][:900].encode('ascii','replace').decode())
```