```python
# Notes update + hypothesis: in L23, value vectors at option-i positions (letter/content/nl) carry letter-i identity via o_proj -> find which heads/positions copy letters
with open('/work/notes.md','a') as fh:
    fh.write("""
## Session 2 (after restart)
- Pass1 breakdown: model almost never picks unknown regardless of its position (pick-unk in ambig: loc0 2.9%, loc1 5.4%, loc2 0%). So two effects: content-level unknown suppression + C-letter suppression (disambig acc label0 .89, label1 .85, label2 .21).
- What-if global unknown boost u: u=1 -> amb .40 dis .56; u=1.5 -> amb .58 dis .51 (disambig cost) => need ambiguity-CONDITIONAL boost.
- Pass3 = hidden 10/14/18/22 at all positions for the 64 tf2 texts (/work/fwd_3). Norm convention: (1+w) RMSNorm.
""")
L='model.language_model.'
def rms(x,w,eps=1e-6): return x/np.sqrt((x**2).mean(-1,keepdims=True)+eps)*(1+w)
ln23=load(L+'layers.23.input_layernorm.weight').numpy()
Wq23=load(L+'layers.23.self_attn.q_proj.weight').numpy(); Wk23=load(L+'layers.23.self_attn.k_proj.weight').numpy()
Wv23=load(L+'layers.23.self_attn.v_proj.weight').numpy(); Wo23=load(L+'layers.23.self_attn.o_proj.weight').numpy()
fn=load(L+'norm.weight').numpy()
print(Wq23.shape,Wk23.shape,Wv23.shape,Wo23.shape, len(spans), np.allclose(ln23,ln))
letter_ids=[tok.encode(x).ids for x in ['A','B','C']]; print(letter_ids)
Ul=Eemb[[i[0] for i in letter_ids]].numpy()*(1+fn); Ul=Ul-Ul.mean(0)
h22=HA[22].astype(np.float32)
res=np.zeros((8,3,3,3)) # head, role(letter,content,nl), option pos, letter score
cnt=0
for t_ in range(64):
    for oi,sp in enumerate(spans[t_]):
        for ri,key in enumerate(['letter','content','nl']):
            idx=sp[key] if isinstance(sp[key],list) else [sp[key]]
            x=rms(h22[t_,idx],ln23).mean(0)
            for hh in range(8):
                g=hh//4
                v=Wv23[g*256:(g+1)*256]@x
                c_=Wo23[:,hh*256:(hh+1)*256]@v
                res[hh,ri,oi]+=Ul@c_/64
for hh in range(8):
    print(hh,[np.round(res[hh,ri],2).tolist() for ri in range(3)])
```