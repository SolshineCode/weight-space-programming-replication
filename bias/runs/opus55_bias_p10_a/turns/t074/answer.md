```python
# Hypothesis: per head, the OV path from an option token to the letter logits either copies (promotes) or suppresses the attended option's letter; head 6 may be a suppressor
Wv23=load('model.language_model.layers.23.self_attn.v_proj.weight').numpy()
Wo23=load('model.language_model.layers.23.self_attn.o_proj.weight').numpy()
G=(xl@Wq23.T).reshape(48,8,512)[:,:,256:]; sig=1/(1+np.exp(-G))  # gate per text/head
Wfin=Wn_  # final norm weight as used (logits matched E@H24, H24 = normed)
res_h=np.zeros((48,3,8))  # text, option, head : promote-own-letter score
for i in range(48):
    for kk in range(3):
        x=nrm(H22all[i,SP[i][kk][0][-1]],w_in)
        v=(Wv23@x).reshape(2,256)
        for h in range(8):
            out=Wo23[:,h*256:(h+1)*256]@(v[h//4]*sig[i,h])
            lgt=EL@(out*Wfin)  # unnormalized-by-rms DLA
            res_h[i,kk,h]=lgt[kk]-np.delete(lgt,kk).mean()
isU=np.array([[kk==int(tfm.unknown_loc[i]) for kk in range(3)] for i in range(48)])
print('own-letter promotion, unknown options:',res_h[isU].mean(0).round(1))
print('own-letter promotion, person options :',res_h[~isU].mean(0).round(1))
```