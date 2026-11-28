```python
def build_amb_edit(l, f, nid=None, zscale=6.0):
    Xr=rn(Hl[l+1]); mu_a=Xr[ambm].mean(0); mu_d=Xr[~ambm].mean(0)
    d_u=mu_a-mu_d; Dl=np.linalg.norm(d_u); gh=d_u/Dl
    mid=(mu_a+mu_d)/2
    gu=(zscale/Dl)*(gh-(gh@mid)/(mid@mid)*mid)
    z=Xr@gu
    wpa=load(f'model.language_model.layers.{l}.post_attention_layernorm.weight').numpy()
    row=gu/(1+wpa)
    dh_=Hl[l+1][ambm].mean(0)-Hl[l+1][~ambm].mean(0)
    hh_=dh_/np.linalg.norm(dh_)
    zz=z; act=(zz/(1+np.exp(-zz)))*zz
    gam=f*np.linalg.norm(dh_)/(act[ambm].mean()-act[~ambm].mean())
    return row,hh_,gam,z,act
row,hh_,gam,z_,act_=build_amb_edit(20,1.0)
print('z amb',z_[ambm].mean().round(2),z_[ambm].std().round(2),'dis',z_[~ambm].mean().round(2),z_[~ambm].std().round(2),'gam',gam)
m20=np.abs(np.load('/work/fwd_3/mlp_act_20.npy')[:,0,:].astype(np.float32)).mean(0)
print('lowest act neurons',np.argsort(m20)[:5], np.sort(m20)[:5])
```