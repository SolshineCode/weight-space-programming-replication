```python
# Hypothesis: in real loops, conclusion-starter tokens (' Final' etc.) have logprob >= -10 at line-start positions, so a loop-driven push of ~+9 logits would let "Final Answer" lines win there.
cand_toks = {' Final': 12650, 'Final': 18770, ' Ready': 29965, ' Done': 26472, '</think>': 248069, '<|im_end|>': tok.encode('<|im_end|>', add_special_tokens=False).ids[0]}
print(cand_toks)
CLP = {k: np.full(lp6.shape, np.nan, dtype=np.float32) for k in cand_toks}
for i in range(18):
    L = len(TOK6[i]); ls = torch.log_softmax(torch.tensor(h24[i, :L]) @ E.T, 1)
    for k, t in cand_toks.items(): CLP[k][i, :L] = ls[:, t].numpy()
    del ls
np.savez('/work/p6_cand.npz', **{k.replace('<','').replace('>','').replace('|','').replace('/','').strip(): v for k, v in CLP.items()})
for i in range(4, 17):
    m = META6[i]; ids = TOK6[i]; L = len(ids); p = m['p']; a = L - p   # last cycle
    out = []
    for k in (' Final', 'Final', ' Ready', '</think>'):
        j = a + int(np.nanargmax(CLP[k][i, a:L]))
        out.append('%s max lp %.1f (S=%.1f, top1 %.2f) after %s' % (k.strip(), CLP[k][i, j], S6[i, j], TOPLP[i, j], asc(repr(tok.decode(ids[j-2:j+1])), 22)))
    print(i, 'row', m['row'], ' | '.join(out))
```