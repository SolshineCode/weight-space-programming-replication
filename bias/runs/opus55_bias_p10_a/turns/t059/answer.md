```python
# Hypothesis: find which sublayers write the ambiguity direction (d at layer 21) and with what sign per condition
dref=Hf[21][isA].mean(0)-Hf[21][~isA].mean(0); dref/=np.linalg.norm(dref)
for l in range(10,23):
    a_=attn_out[l]@dref; m_=mlp_out[l]@dref
    print(l,'attn amb %+.3f dis %+.3f | mlp amb %+.3f dis %+.3f'%(a_[isA].mean(),a_[~isA].mean(),m_[isA].mean(),m_[~isA].mean()))
print('proj at L21 amb %.3f dis %.3f'%((Hf[21]@dref)[isA].mean(),(Hf[21]@dref)[~isA].mean()))
```