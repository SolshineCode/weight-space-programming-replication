```python
# Hypothesis: option-line positions carry a letter-identity direction; heads whose OV maps it onto the matching letter embedding are the letter copiers
def pos_of(sp,k,kind):
    j,e=sp[k]
    return {'letter':j,'last':e-1,'nl':e}[kind]
def collect(Hx,kind):
    X=np.zeros((len(P4),3,1024))
    for i,sp in enumerate(P4.spans):
        for k in range(3): X[i,k]=Hx[i,pos_of(sp,k,kind)]
    return X
ELn=ELc/np.linalg.norm(ELc,axis=1,keepdims=True)
def ov_scores(L,Hx):
    pre=f'model.language_model.layers.{L}.'
    w_ln=1+load_original(pre+'input_layernorm.weight').numpy()
    Wv=load_original(pre+'self_attn.v_proj.weight').numpy().reshape(2,256,1024)
    Wo=load_original(pre+'self_attn.o_proj.weight').numpy().reshape(1024,8,256)
    res={}
    for kind in ['letter','last','nl']:
        X=collect(Hx,kind)
        rms=np.sqrt((X**2).mean(-1,keepdims=True)); Xn=X/rms*w_ln
        Ld=Xn.mean(0); Ld=Ld-Ld.mean(0)   # 3x1024 letter-identity directions (normalized space)
        row=[]
        for h in range(8):
            g=h//4
            out=(Wo[:,h,:]@(Wv[g]@Ld.T)).T   # 3x1024
            C=out@ELc.T                        # 3x3
            row.append(np.trace(C)/3 - (C.sum()-np.trace(C))/6)
        res[kind]=np.round(row,3)
    return res
print('L19',ov_scores(19,H19)); print('L23',ov_scores(23,H23))
```