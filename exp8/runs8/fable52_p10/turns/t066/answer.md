```python
# Hypothesis: the loop-state direction opens the output gates of copy heads in full-attention layers 15/19/23 (gate = second half of each head's q_proj block). Linear readout: mean gate pre-activation shift per head for the loop direction vs random directions.
def gate_shift(l, vec, rms):
    Wq=load_original(f'model.language_model.layers.{l}.self_attn.q_proj.weight').numpy()
    win=load_original(f'model.language_model.layers.{l}.input_layernorm.weight').numpy()
    v=win*vec/rms
    out=Wq@v  # 4096
    out=out.reshape(8,512)
    return out[:,:256], out[:,256:]   # query part, gate part (assumed layout: per head [q(256), gate(256)])
rngs=np.random.RandomState(0)
for l in [3,7,11,15,19,23]:
    H=np.asarray(HS5[l],dtype=np.float32)
    rms=np.sqrt((H[loop_txt[0],100:300]**2).mean())
    rd=RD[l].mean(0)
    qs,gs=gate_shift(l, rd, rms)
    nul=[]
    for _ in range(20):
        rv=rngs.randn(1024).astype(np.float32); rv*=np.linalg.norm(rd)/np.linalg.norm(rv)
        q0,g0=gate_shift(l, rv, rms); nul.append([g0.mean(1), np.abs(g0).mean(1), np.abs(q0).mean(1)])
    nul=np.array(nul)
    print(f'L{l} |RD|/|x|={np.linalg.norm(rd)/(rms*32):.2f}  gate mean shift per head:', np.round(gs.mean(1),2), '| null sd of mean:', np.round(nul[:,0].std(0).mean(),3))
    print('      gate |shift| per head:', np.round(np.abs(gs).mean(1),2), ' null:', np.round(nul[:,1].mean(),2), '| query |shift|:', np.round(np.abs(qs).mean(1),2), ' null:', np.round(nul[:,2].mean(),2))
```