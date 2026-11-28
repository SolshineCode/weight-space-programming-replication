```python
# Check what earlier per-head reconstruction holds: info keys, att_all shapes, recon vs actual L23 attn output
print(info[0].keys(), [ (k, getattr(x,'shape',None)) for k,x in info[0].items()])
print(type(att_all[0]), getattr(att_all[0],'shape',None))
mo23=M[23].astype(np.float32)@np.asarray(WD[23]).T
ao23=H[24].astype(np.float32)-H[23].astype(np.float32)-mo23
print('recon corr', np.corrcoef(recon.ravel(), ao23.ravel())[0,1], np.linalg.norm(recon-ao23)/np.linalg.norm(ao23))
print(len(tf_texts), tf_ids[:3]==t2[:3], lens_[:5], all_texts[48][:80] if isinstance(all_texts[48],str) else '')
```