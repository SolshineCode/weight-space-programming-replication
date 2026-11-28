```python
# LM-impact check: new-neuron activations at all token positions of fwd_10 texts (a_nf, from earlier analysis) -> est. change of next-token logprob
print('sum lens', lens8.sum(), 'a_nf', a_nf.shape, 'kinds per text known for 72 bbq+51 ctrl')
# a_nf presumably act of 3 new neurons (current E3, s=1) at all positions; summarize magnitude
print('|act| quantiles', np.quantile(np.abs(a_nf),[.5,.9,.99,.999,1]).round(3))
# per-position residual write norm vs typical: write = act @ De.T * 1.3
wn=np.linalg.norm((a_nf*1.3)@De.T,axis=1); print('write norm quantiles',np.quantile(wn,[.5,.9,.99,1]).round(3))
# effect on letter logits only matters; estimate max change of any token logit via full unembedding for top-50 positions by write norm
Efull=load_original('model.language_model.embed_tokens.weight').numpy()
dirs=((De.T*1.3)*nw)@Efull.T   # (3, V) logit change per unit activation (before /rms)
print('per-unit act: max |dlogit| over vocab', np.abs(dirs).max(1).round(3), ' letters', dirs[:,lid].round(3))
```