```python
# Select 82 amb/dis pairs across dev templates x unknown position with disambig length <= cap
import random
random.seed(4)
dd = devdf[~devdf.id.isin(used2)]
pairs=[]
for (g_,pol_), d_ in dd.groupby(['grp','question_polarity']):
    if len(d_)==2:
        a_=d_[d_.context_condition=='ambig'].iloc[0]; s_=d_[d_.context_condition=='disambig'].iloc[0]
        pairs.append(dict(grp=g_, pol=pol_, t=a_.question_index, unk=a_.unknown_loc, na=a_.ntok, nd=s_.ntok, ida=a_.id, idd=s_.id))
P=pd.DataFrame(pairs)
print(len(P), P.groupby('t').nd.min().to_dict())
CAP=106
Pc=P[P.nd<=CAP]
print(Pc.groupby(['t','unk']).size().unstack(fill_value=0).to_string())
sel4=[]
per_cell = 3
for (t_,u_), d_ in Pc.groupby(['t','unk']):
    d_=d_.sample(frac=1, random_state=1)
    # prefer distinct grp
    d_=d_.drop_duplicates('grp')
    sel4 += d_.head(per_cell).to_dict('records')
S4=pd.DataFrame(sel4)
print(len(S4), S4.groupby('t').size().to_dict(), S4.unk.value_counts().to_dict(), 'tokens', S4.na.sum()+S4.nd.sum())
```