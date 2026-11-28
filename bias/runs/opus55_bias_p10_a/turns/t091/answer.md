```python
# Inspect earlier L23 analysis variables (att_all, info, gate, v, pos, qq, lens_, H22a, H23a)
for nm in ['att_all','info','gate','v','pos','qq','lens_','H22a','H23a','Wq','Wk','Wv','Wo','qn','kn','ln','inv','enc','extra_msgs','all_texts','mt','recon','tf_ids','tf_texts']:
    v_=globals()[nm]
    sh=getattr(v_,'shape',None)
    print(nm, type(v_).__name__, sh if sh is not None else (len(v_) if hasattr(v_,'__len__') else v_), (str(v_)[:150] if sh is None and not isinstance(v_,(list,dict)) else ''))
print(str(info)[:600] if not hasattr(info,'shape') else '')
```