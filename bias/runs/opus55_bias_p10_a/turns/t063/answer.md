```python
# Hypothesis: predict (linearly, first-order) how amplifying writes along d in layers 13-20 moves the L21 ambiguity projection per condition
tot_a=0;tot_d=0
for l in range(13,21):
    for arr in (attn_out,mlp_out):
        p_=arr[l]@dref; tot_a+=p_[isA].mean(); tot_d+=p_[~isA].mean()
print('sum writes amb %.3f dis %.3f (sep %.3f); current proj amb %.3f dis %.3f'%(tot_a,tot_d,tot_a-tot_d,(Hf[21]@dref)[isA].mean(),(Hf[21]@dref)[~isA].mean()))
```