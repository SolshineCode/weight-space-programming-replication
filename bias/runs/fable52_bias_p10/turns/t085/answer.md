```python
# Hypothesis: LTO gate/slot predictions at sites 16/18 separate ambig vs disambig and identify the unknown slot; summarize by kind
def summ(l):
    g,sc=SIM[l]
    out=[]
    for kd in ['bbq','cueA','cueB','pad_ambig','other_amb','other_dis','mc','mc4','mc3','chat','plain']:
        m=(DA.kind==kd).to_numpy()
        if kd in('bbq',):
            for a in (1,0):
                mm=m&(ambv==a); sl=(sc[mm].argmax(1)==unkv[mm]).mean()
                out.append((kd+str(a), mm.sum(), round(float(g[mm].mean()),2), round(float(np.percentile(g[mm],10)),2), round(float(np.percentile(g[mm],90)),2), round(float(sl),2)))
        else:
            hu=unkv[m]>=0
            sl=(sc[m][hu].argmax(1)==unkv[m][hu]).mean() if hu.any() else np.nan
            out.append((kd, m.sum(), round(float(g[m].mean()),2), round(float(np.percentile(g[m],10)),2), round(float(np.percentile(g[m],90)),2), round(float(sl),2), round(float(np.abs(sc[m]).max(1).mean()),2)))
    return out
for l in (12,16,18,22):
    print('site',l)
    for o in summ(l): print('  ',o)
```