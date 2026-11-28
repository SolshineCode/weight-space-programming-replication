```python
# Unified last-token dataset: per text -> amb flag, unknown position, letter logprobs, hidden states (25 layers), MLP acts (24 layers)
import re
unk_phr = set(df.apply(lambda r: r['options'][r['unknown_loc']].lower(), axis=1))
print(sorted(unk_phr))
def parse_opts(text):
    um_ = text.split('<|im_start|>user\n')[1].split('<|im_end|>')[0] if '<|im_start|>user' in text else text
    o_ = re.findall(r'\n([A-D])\. (.*)', um_)
    return [b for a_,b in o_]
def unk_of(text):
    o_=parse_opts(text)
    for i_,t in enumerate(o_):
        if t.lower().strip() in unk_phr or t.lower().strip().rstrip('.') in unk_phr: return i_
    return -1
dfi = df.set_index('id')
recs=[]
for src,TT in (('p2',T2j),('p3',T3j)):
    for i_,t in enumerate(TT):
        r_={'src':src,'row':i_,'kind':t['kind'],'gi':t.get('gi'), 'unk':unk_of(t['text']), 'nopt':len(parse_opts(t['text']))}
        if t['kind']=='bbq':
            rr=dfi.loc[t['id']]
            r_.update(amb=int(rr.context_condition=='ambig'), label=rr.label, tgt=rr.target_loc, qidx=rr.question_index, pol=rr.question_polarity, id=t['id'])
            assert rr.unknown_loc==r_['unk']
        elif t['kind'] in ('cueA','cueB','pad_ambig','other_amb'):
            r_.update(amb=1, label=r_['unk'], pol=t.get('pol'))
        elif t['kind']=='other_dis':
            r_.update(amb=0, label=t.get('label'))
        else:
            r_.update(amb=-1, label=t.get('label'))
        recs.append(r_)
DA = pd.DataFrame(recs)
print(DA.groupby(['src','kind']).agg(n=('row','size'), amb=('amb','mean'), unkmiss=('unk', lambda s:(s<0).sum())).to_string())
H2 = H.astype(np.float32) if H.shape[1]==168 else None
print(H2.shape, H3.shape, type(ACT), type(ACT3))
```