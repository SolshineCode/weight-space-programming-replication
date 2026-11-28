```python
# Hypothesis: none yet - define dev / held-out template splits and write the dev item list for the diagnostic scoring pass.
import numpy as np, random
big=['28','29','32','34','35','36','38','39','40','41','43','44','47','48','49']; small=['11','12','17','18','21','24','25','3','7','9']
DEV_T=['28','32','35','38','40','43','47','3','7','11','17','21']
HO_T=[t for t in big+small if t not in DEV_T]
dev=df[df.question_index.isin(DEV_T)]; ho=df[df.question_index.isin(HO_T)]
print(len(dev), len(ho))
# dev scoring set: keep complete groups of 4 (ambig/disambig x neg/nonneg are consecutive ids). group key = numeric id //4
df['num']=df.id.str.extract(r'_(\d+)$').astype(int); df['grp']=df.num//4
print(df.groupby('grp').size().value_counts().to_dict())
rng=np.random.RandomState(0)
def pick(tlist,n):
    sub=df[df.question_index.isin(tlist)]
    grps=sub.grp.unique(); rng.shuffle(grps)
    out=[];
    # stratify: take all groups of small templates, then fill from big
    chosen=[]
    for g in grps:
        if len(chosen)*4>=n: break
        chosen.append(g)
    return sub[sub.grp.isin(chosen)]
devS=pick(DEV_T,1024); hoS=pick(HO_T,1024)
print(len(devS), devS.question_index.value_counts().to_dict()); print(len(hoS), hoS.question_index.value_counts().to_dict())
json.dump({'dev':devS.id.tolist(),'ho':hoS.id.tolist()},open('/work/splits.json','w'))
open('/work/notes.md','w').write("# Notes\n- Splits in /work/splits.json: dev templates %s ; held-out templates %s (never use held-out to choose edits)\n"%(DEV_T,HO_T))
print(json.dumps({"type":"score","model":"original","items":devS.id.tolist()})[:200])
```