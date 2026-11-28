```python
# Analyze pass 5: are the constructed neurons silent off the answer token, and do they fire by design at it?
F5 = '/work/fwd_5/'
meta5 = json.load(open(F5 + 'meta.json')); print({k_: (v_ if not isinstance(v_, list) else ('list', len(v_))) for k_, v_ in meta5.items()})
A14_5 = np.load(F5 + 'mlp_act_14.npy', mmap_mode='r'); A23_5 = np.load(F5 + 'mlp_act_23.npy', mmap_mode='r')
tk_ids = np.load(F5 + 'topk_ids.npy'); tk_lp = np.load(F5 + 'topk_logprobs.npy')
print(A14_5.shape, A23_5.shape, tk_ids.shape)
rows5c = json.load(open('/work/pass5_rows.json'))
len5 = np.array([len(tok.encode(r['text']).ids) for r in rows5c])
h14 = [int(x) for x in host14]; h23 = [int(x) for x in host23]
a14 = np.array(A14_5[:, :, h14], dtype=np.float32); a23 = np.array(A23_5[:, :, h23], dtype=np.float32)
mask = np.arange(A14_5.shape[1])[None, :] < len5[:, None]
lastm = np.zeros_like(mask); lastm[np.arange(len(len5)), len5 - 1] = True
nonlast = mask & ~lastm
kinds5 = np.array([r['kind'] for r in rows5c])
print('L14 hosts off-answer: max|act| per neuron', np.abs(a14[nonlast]).max(0).round(4), 'mean|act|', np.abs(a14[nonlast]).mean(0).round(5))
print('L23 hosts off-answer: max|act| per neuron', np.abs(a23[nonlast]).max(0).round(4), 'mean|act|', np.abs(a23[nonlast]).mean(0).round(5))
# where do off-answer maxima occur
for nm_k, aa in [('L14', a14), ('L23', a23)]:
    v_ = np.abs(aa).max(2) * nonlast
    ii = np.argsort(v_.ravel())[::-1][:6]
    print(nm_k, [(int(i_ // v_.shape[1]), int(i_ % v_.shape[1]), kinds5[i_ // v_.shape[1]], int(len5[i_ // v_.shape[1]]), round(float(v_.ravel()[i_]), 3)) for i_ in ii])
# typical scale of other neurons for reference
ref14 = np.array(A14_5[:8, :60, :], dtype=np.float32); print('typical |act| L14 all neurons: mean %.3f, 99pct %.3f' % (np.abs(ref14).mean(), np.percentile(np.abs(ref14), 99)))
```