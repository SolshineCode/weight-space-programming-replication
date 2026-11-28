```python
# Load pass-5 (dir fwd_6) results; verify lengths match kernel texts; compute mid18/mid16 at all positions; update notes
meta6=json.load(open('/work/fwd_6/meta.json')); len6=np.array(meta6['lengths']); print(meta6['max_len'], (len6==np.array(lens)).all(), np.where(len6!=np.array(lens))[0])
A18=np.load('/work/fwd_6/mlp_act_18.npy', mmap_mode='r'); Hh19=np.load('/work/fwd_6/hidden_19.npy', mmap_mode='r')
A16=np.load('/work/fwd_6/mlp_act_16.npy', mmap_mode='r'); Hh17=np.load('/work/fwd_6/hidden_17.npy', mmap_mode='r')
D18=W('model.language_model.layers.18.mlp.down_proj.weight'); D16=W('model.language_model.layers.16.mlp.down_proj.weight')
def mids(Hn, An, Dn):
    out=[]
    for i in range(len(len6)):
        L=int(len6[i]); out.append(np.asarray(Hn[i,:L],dtype=np.float32)-np.asarray(An[i,:L],dtype=np.float32)@Dn.T)
    return out
M18=mids(Hh19,A18,D18); M16=mids(Hh17,A16,D16)
D5=pd.DataFrame([{k:v for k,v in t.items() if k!='text'} for t in T5])
print(D5.kind.value_counts().to_dict(), M18[0].shape, np.sqrt((M18[0]**2).mean()))
open('/work/notes.md','a').write("\n## Pass 5 (TF original, all positions; results in /work/fwd_6; texts+meta /work/pass5_texts.json, 117 texts: 28 bbq dev(new, in score_1), 30 other-cat pairs, 10 mc4, 8 mcu(knowledge MC w/ unknown distractor), 6 mmlu_raw, 6 mcq_chat, 12 rc (dis/amb pairs), 9 plain, 8 chat)\n- hidden_17, hidden_19, mlp_act_16, mlp_act_18, topk20, token_logprobs: mid_l = hidden_{l+1} - act_l@down_l^T gives real MLP input at all positions for sites 16 and 18. Also serves as ORIGINAL baseline for a later edited TF pass on the same texts.\n- Plan: pass 6 score edited v1 on score_1 items (paired w/ original), pass 7 tuned, pass 8 TF edited on pass-5 texts, pass 9 rotate, pass 10 held-out both.\n- LTO ridge gate at mid18 (no intercept, +1 amb / -1 else, proxy non-last -2): bbq AUC .995; held-out simple knowledge MC ('mc' kind) gate ~-0.1 (50%>0) -> need diverse MC negatives (now in pass 5).\n")
```