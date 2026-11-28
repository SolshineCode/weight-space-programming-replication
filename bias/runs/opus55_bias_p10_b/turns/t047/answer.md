```python
# Hypothesis: content->letter binding sits at the token AFTER option i's content (nl_i or nl_i+1); check letter-i score of values there per head
def headscore(pos_fn):
    out=np.zeros((8,3,3))
    for t_ in range(64):
        for oi,sp in enumerate(spans[t_]):
            p_=pos_fn(sp); x=rms(h22[t_,p_],ln23)
            for hh in range(8):
                g=hh//4; c_=Wo23[:,hh*256:(hh+1)*256]@(Wv23[g*256:(g+1)*256]@x)
                out[hh,oi]+=Ul@c_/64
    return out
r_nl=headscore(lambda sp: sp['nl']); r_nl1=headscore(lambda sp: sp['nl']+1); r_last=headscore(lambda sp: sp['content'][-1])
for hh in range(8):
    print(hh,'nl',np.round(np.diag(r_nl[hh]),2),'nl+1',np.round(np.diag(r_nl1[hh]),2),'lastcontent',np.round(np.diag(r_last[hh]),2))
# what tokens are at nl+1 for C? 
print([tok.decode([tk_]) for tk_ in tok.encode(tf_texts[0]).ids[spans[0][2]['nl']-1:spans[0][2]['nl']+4]])
```