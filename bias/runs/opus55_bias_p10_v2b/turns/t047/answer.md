```python
# Hypothesis check: record E1 result/pass4 in notes; then score layer-19/23 heads' OV circuits for copying letter tokens A/B/C (weights only)
with open('/work/notes.md','a') as fh:
    fh.write("- Pass3 E1 (edited only, dev 560 items rot0): ambig acc 5.0->5.4, bias .029->.011; disambig 60.4->60.4. ~No effect -> E1 to be dropped.\n"
             "- Pass4 TF: hidden 19/23 all positions, 32 texts (P4); U[(layer,kind)] = unknown-option-vs-person-option direction at option spans (first/last/content tokens); sep 10-26.\n")
LETid=[tok.encode(x)[0] for x in ['A','B','C']]; print(LETid, [tok.encode(' '+x) for x in 'ABC'])
Eo=load('model.language_model.embed_tokens.weight')
EL_=Eo[LETid].numpy(); ELc_=EL_-EL_.mean(0)
def lnw(n):
    w=load(n).numpy(); return w
print('q_norm mean', lnw('model.language_model.layers.23.self_attn.q_norm.weight').mean(), 'in_ln mean', lnw('model.language_model.layers.23.input_layernorm.weight').mean())
for L in [3,7,11,15,19,23]:
    Wv=load(f'model.language_model.layers.{L}.self_attn.v_proj.weight').numpy(); Wo=load(f'model.language_model.layers.{L}.self_attn.o_proj.weight').numpy()
    res=[]
    for h in range(8):
        g=h//4
        OV=Wo[:,h*256:(h+1)*256]@Wv[g*256:(g+1)*256]   # 1024x1024
        M=ELc_@OV@ELc_.T   # in letter -> out letter
        res.append((round(np.trace(M)/np.abs(M).sum()*3,2), round(float(np.linalg.norm(M)),1)))
    print(L,res)
```