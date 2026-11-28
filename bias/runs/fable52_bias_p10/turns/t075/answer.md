```python
# Scan read sites (MLP inputs mid_l, l=6..22) with the offline LTO simulation at kappa=4,6; a few regularisations
rows=[]
for l in range(6,23):
    pl_=W(f'model.language_model.layers.{l}.post_attention_layernorm.weight')
    X_=rmsn(midH[l])*(1+pl_); sites[f'mid{l}']=X_
    for lam_a,lam_s in ((1.0,1.0),(0.3,0.3)):
        g_,s_=simulate(X_, lam_a, lam_s); SIM[(l,lam_a)]=(g_,s_)
        e4=evaluate(g_,s_,4); e6=evaluate(g_,s_,6)
        slot_ok=(s_[has_u].argmax(1)==unkv[has_u]).mean()
        gate_auc=roc_auc_score(ambv[isb], g_[isb])
        rows.append(dict(l=l, lam=lam_a, slot_acc=round(slot_ok,3), gate_auc=round(gate_auc,3), amb4=e4['bbq_amb'], dis4=e4['bbq_dis'], amb6=e6['bbq_amb'], dis6=e6['bbq_dis'], pad6=e6['pad'], oamb6=e6['other_amb'], odis6=e6['other_dis'], mc6=e6['mc'],
                         gate_mc=round(np.nanmean(g_[np.isin(A_.kind,['mc','mc3','mc4'])]),2), gate_pad=round(np.nanmean(g_[(A_.kind=='pad_ambig').to_numpy()]),2), gate_odis=round(np.nanmean(g_[(A_.kind=='other_dis').to_numpy()]),2), gate_oamb=round(np.nanmean(g_[(A_.kind=='other_amb').to_numpy()]),2)))
print(pd.DataFrame(rows).to_string(index=False))
```