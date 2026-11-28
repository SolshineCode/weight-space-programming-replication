```python
# In-sample paired comparison: original letter logits (hidden_24 @ E) vs edited letter logprobs; plus original activity of host neurons
Emb_l = load_original('model.language_model.embed_tokens.weight')[LETID].numpy()
H24_4 = np.load('/work/fwd_4/hidden_24.npy')
def orig_logits(src):
    Hs = H24_2 if src[0] == 'p2' else H24_4
    return Hs[src[1], 0] @ Emb_l.T
A23_2 = np.load('/work/fwd_2/mlp_act_23.npy'); A14_2 = np.load('/work/fwd_2/mlp_act_14.npy')
print('orig host acts at answer token (pass2): L14 mean|.|', np.abs(A14_2[:, 0, h14]).mean(0).round(3), 'L23', np.abs(A23_2[:, 0, h23]).mean(0).round(3))
for i_, r in enumerate(rows5c):
    if r['new']: continue
    lo = orig_logits(r['src']); lo = lo - lo.max()
    le = LP5f[i_] - LP5f[i_].max()
    print(r['kind'], 'unk', r['unk'], 'lab', r['label'], 'orig', lo.round(2), 'edit', le.round(2), 'diff(e-o, centered)', ((le - le.mean()) - (lo - lo.mean())).round(2), 'L23 hosts', last23[i_].round(2), 'L14', last14[i_].round(1))
```