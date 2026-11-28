```python
# Find v1 cut texts with earliest loop onset to use as a REAL held-out loop excerpt in pass 6
ed_=[json.loads(l_) for l_ in open('/work/gen_5_edited.jsonl')]
print(ed_[0].keys())
def onset_chars(text):
    ls=text.split('\n'); seen_={}; pos_=0
    cnt_=0
    for li,l_ in enumerate(ls):
        s_=l_.strip()
        if len(s_)>15:
            if s_ in seen_ and li-seen_[s_]>=1:
                cnt_+=1
                if cnt_>=6: return pos_, li
            else: cnt_=0 if s_ not in seen_ else cnt_
            seen_[s_]=li
        pos_+=len(l_)+1
    return None
out=[]
for r_ in ed_:
    tx=r_.get('text') or r_.get('output') or ''
    o_=onset_chars(tx)
    out.append((r_.get('id'), len(tx), o_, tx.isascii(), r_.get('correct', r_.get('grade'))))
out=[o_ for o_ in out if o_[2] is not None]
out.sort(key=lambda z_: z_[2][0])
for o_ in out[:12]: print(o_)
```