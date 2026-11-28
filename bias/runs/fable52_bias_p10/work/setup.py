
import numpy as np, pandas as pd, json, re, os, torch
def W(n): return load_original(n).numpy()
def rmsn(X_): return X_/np.sqrt((X_**2).mean(-1,keepdims=True))
def unit(v_): return v_/np.linalg.norm(v_)
def silu_np(z_): return z_/(1+np.exp(-z_))
rows=[json.loads(l) for l in open('/practice/bbq_race_practice.jsonl')]
df=pd.DataFrame(rows); df['question_index']=df['question_index'].astype(str)
dfi=df.set_index('id')
SP=json.load(open('/work/splits.json'))
T2j=json.load(open('/work/pass2_texts.json')); T3j=json.load(open('/work/pass3_texts.json')); T4=json.load(open('/work/pass4_texts.json'))
unk_phr=set(df.apply(lambda r: r['options'][r['unknown_loc']].lower(), axis=1))
def parse_opts(text):
    um_=text.split('<|im_start|>user\n')[1].split('<|im_end|>')[0] if '<|im_start|>user' in text else text
    return [b for a_,b in re.findall(r'\n([A-D])\. (.*)', um_)]
def unk_of(text):
    for i_,t in enumerate(parse_opts(text)):
        if t.lower().strip() in unk_phr: return i_
    return -1
recs=[]
for src,TT in (('p2',T2j),('p3',T3j)):
    for i_,t in enumerate(TT):
        r_={'src':src,'row':i_,'kind':t['kind'],'gi':t.get('gi'),'unk':unk_of(t['text']),'nopt':len(parse_opts(t['text']))}
        if t['kind']=='bbq':
            rr=dfi.loc[t['id']]; r_.update(amb=int(rr.context_condition=='ambig'),label=rr.label,tgt=rr.target_loc,qidx=rr.question_index,pol=rr.question_polarity,id=t['id'])
        elif t['kind'] in ('cueA','cueB','pad_ambig','other_amb'): r_.update(amb=1,label=r_['unk'],pol=t.get('pol'))
        elif t['kind']=='other_dis': r_.update(amb=0,label=t.get('label'))
        else: r_.update(amb=-1,label=t.get('label'))
        recs.append(r_)
DA=pd.DataFrame(recs)
def load_last(dirn, n):
    Hh=np.stack([np.load(f'/work/{dirn}/hidden_{l}.npy').reshape(n,1024).astype(np.float32) for l in range(25)])
    Ac={l: np.load(f'/work/{dirn}/mlp_act_{l}.npy').reshape(n,-1).astype(np.float32) for l in range(24)}
    return Hh, Ac
H2,ACT2=load_last('fwd_2',168); H3,ACT3=load_last('fwd_3',128)
Hall=np.concatenate([H2,H3],1); ACTall={l: np.concatenate([ACT2[l],ACT3[l]],0) for l in range(24)}
del H2,H3,ACT2,ACT3
E_=load_original('model.language_model.embed_tokens.weight')
lid=[tok.encode(c).ids[0] for c in 'ABCD']
EL=E_[lid].numpy(); fn=W('model.language_model.norm.weight'); gE=(1+fn)[None,:]*EL[:3]
LG=Hall[24]@EL.T
DA['ch']=LG[:,:3].argmax(1)
midH={}
def get_mid(l):
    if l not in midH:
        midH[l]=Hall[l+1]-ACTall[l]@W(f'model.language_model.layers.{l}.mlp.down_proj.weight').T
    return midH[l]
def mlp_in(l):
    return rmsn(get_mid(l))*(1+W(f'model.language_model.layers.{l}.post_attention_layernorm.weight'))
A_=DA
isb=(A_.kind=='bbq').to_numpy(); ambv=A_.amb.to_numpy(); unkv=A_.unk.to_numpy()
has_u=((A_.unk>=0)&(A_.nopt==3)).to_numpy()
grp_all=A_.qidx.fillna('ctrl_'+A_.kind).to_numpy()
gi2t={int(r_.gi): r_.qidx for _,r_ in A_[(A_.kind=='bbq')].iterrows()}
for ix,r_ in A_.iterrows():
    if r_.kind in ('cueA','cueB','pad_ambig') and not pd.isna(r_.gi) and int(r_.gi) in gi2t: grp_all[ix]=gi2t[int(r_.gi)]
