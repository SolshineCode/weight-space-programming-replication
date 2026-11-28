```python
# Hypothesis: split layer-23 contribution into attention (per head) vs MLP; check stored arrays
for nm in ['H22a','H23a','attn_out','mlp_out','headDLA','mlp23','outs','recon','attn_true','A23','att_all']:
    v_=globals()[nm]; print(nm, getattr(v_,'shape',None) if not isinstance(v_,list) else ('list',len(v_), getattr(v_[0],'shape',None)))
```