```python
# Which controls change under current E3, and toward what? (gen items: correctness vs gen_ans; oth_*: other BBQ categories)
dl,act=est(Wg[chg],Wu[chg],Wd[:,chg],XL[ctrl],sL[ctrl])
dl0,_=est(Wg0[chg],load_original('model.language_model.layers.23.mlp.up_proj.weight').numpy()[chg],load_original('model.language_model.layers.23.mlp.down_proj.weight').numpy()[:,chg],XL[ctrl],sL[ctrl])
new=lgL[ctrl]+dl-dl0; p0=lgL[ctrl].argmax(1); p1=new.argmax(1)
ga=np.array(gen_ans)
for i in np.where(p0!=p1)[0]:
    print(i, kc[i], 'orig',p0[i],'new',p1[i], 'ans', ga[i] if i<38 else '-', 'dl',dl[i].round(2)-dl0[i].round(2))
print('gen acc orig', (p0[:38]==ga).mean().round(3),'new',(p1[:38]==ga).mean().round(3))
print('C8m sample', C8m[38:48])
```