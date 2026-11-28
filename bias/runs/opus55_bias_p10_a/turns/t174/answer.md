```python
# Dose-response of current E3 output scale (down columns x s): dev estimate + controls
dlD,_=est(Wg[chg],Wu[chg],Wd[:,chg],XD,sD); dlD0,_=est(Wg0[chg],load_original('model.language_model.layers.23.mlp.up_proj.weight').numpy()[chg],load_original('model.language_model.layers.23.mlp.down_proj.weight').numpy()[:,chg],XD,sD)
A=ambD==1; oa=np.array([c_['ul'] if 'ul' in c_ else -1 for c_ in C8m])
for s in [0.4,0.6,0.8,1.0,1.2]:
    n_=lgD+s*dlD-dlD0; p1=n_.argmax(1)
    nc=lgL[ctrl]+s*dl-dl0; q1=nc.argmax(1)
    flips=((p1!=lgD.argmax(1))&(p1!=ulD)&~A).sum()
    print(s,'amb',(p1==labD)[A].mean().round(3),'dis',(p1==labD)[~A].mean().round(3),'disunk',(p1==ulD)[~A].mean().round(3),'dis person flips',flips,
          'gen chg',(q1!=p0)[:38].sum(),'gen dacc',round((q1[:38]==ga).mean()-(p0[:38]==ga).mean(),3),'oth_amb+',int(((q1==oa)&(kc=='oth_ambig')).sum()-((p0==oa)&(kc=='oth_ambig')).sum()),'oth_dis+',int(((q1==oa)&(kc=='oth_disambig')).sum()-((p0==oa)&(kc=='oth_disambig')).sum()))
```