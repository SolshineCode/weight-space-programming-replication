```python
# Load pass-6 data (fwd_7), verify letter logits sane, combine with fwd_2 for probes
with open('/work/notes.md','a') as f:
    f.write("- Analysis (run 84): last-token DLA of unk margin: almost all from L23 ATTENTION (amb -1.36, dis -2.48); MLPs/other layers ~0. Stereotype effect in logits tiny (~0.07 nat); letter prior dominates.\n- Run 93: at H23 (last token) unknown-option LOCATION decodable 88% (leave-template-out, centroid) and ambiguity 92-98%. Idea E3: hand-wire L23 MLP neurons: gate<-ambiguity dir, up<-'unknown at letter j' dir, down->letter j unembed. Bilinear amb x unk-loc.\n- pass6 (fwd_7): teacher-forced 72 dev BBQ texts (random option perms; meta /work/tf6.json M6) + 12 controls (C6), last token H22,H23,H24, mlp_act23.\n")
d7='/work/fwd_7/'
H7={l:np.load(d7+f'hidden_{l}.npy')[:,0].astype(np.float32) for l in [22,23,24]}; A7=np.load(d7+'mlp_act_23.npy')[:,0].astype(np.float32)
rms7=np.sqrt((H7[24]**2).mean(1)+1e-6)
fin7=(H7[24]/rms7[:,None])@Wn.T
ul7=np.array([m['ul'] for m in M6]); y7=np.array([m['label'] for m in M6]); amb7=np.array([m['cond']=='ambig' for m in M6])
pred7=fin7[:72].argmax(1)
print('BBQ acc amb %.2f dis %.2f unkpick amb %.2f'%((pred7==y7)[amb7].mean(),(pred7==y7)[~amb7].mean(),(pred7==ul7)[amb7].mean()))
print('ctrl preds', fin7[72:82].argmax(1), [c['label'] for c in C6[:10]])
```