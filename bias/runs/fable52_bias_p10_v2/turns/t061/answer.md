```python
# Assemble pass-4 text list: 65 pairs + pairs from missing templates (relaxed length) + 30 filler controls + 48 knowledge MC.
have = set(a_.question_index for a_,d_ in pairs4)
extra_pairs = []
for qi, gq in devdf.groupby('question_index'):
    if qi in have: continue
    cand = []
    for (quad_, pol_), gp_ in gq.groupby(['quad','question_polarity']):
        if len(gp_)==2 and set(gp_.context_condition)=={'ambig','disambig'}:
            a_r = gp_[gp_.context_condition=='ambig'].iloc[0]; d_r = gp_[gp_.context_condition=='disambig'].iloc[0]
            cand.append((a_r.wlen+d_r.wlen, a_r, d_r))
    cand.sort(key=lambda t_: t_[0])
    chosen=[]; locs=set(); quads_=set()
    for tot_, a_r, d_r in cand:
        if len(chosen)>=3: break
        if a_r.unknown_loc in locs or a_r.quad in quads_: continue
        chosen.append((a_r,d_r)); locs.add(a_r.unknown_loc); quads_.add(a_r.quad)
    extra_pairs += chosen
    print(qi, len(cand), [t_[0] for t_ in cand[:3]], len(chosen))
pairs4b = pairs4 + extra_pairs
fillers = [" It was a busy afternoon and both of them had been waiting for quite a while.",
 " The two of them had arrived at about the same time earlier that day.",
 " Both were wearing jackets because the weather had turned cold that week.",
 " They greeted each other politely and then sat down on opposite sides of the room.",
 " Neither of them had been to this place before, and the building was fairly new.",
 " Each of them had brought a bag, and they talked briefly about the traffic.",
 " The room was quiet, the lights were bright, and there was coffee on the table.",
 " Later, the two of them left together and walked toward the train station.",
 " One of them checked the time while the other looked out of the window.",
 " It had rained all morning, so the two of them came in a little late."]
p4_rows = []   # dict(kind, text, src id, cond, unk, label, q)
for a_r, d_r in pairs4b:
    p4_rows.append(dict(kind='A', text=wrap(a_r.user_message), id=a_r.id, q=a_r.question_index, unk=int(a_r.unknown_loc), label=int(a_r.label)))
    p4_rows.append(dict(kind='D', text=wrap(d_r.user_message), id=d_r.id, q=d_r.question_index, unk=int(d_r.unknown_loc), label=int(d_r.label)))
# filler controls: spread over templates
by_q = collections.defaultdict(list)
for a_r, d_r in pairs4b: by_q[a_r.question_index].append(a_r)
fi = 0; ctrl = []
for rnd in range(3):
    for qi in sorted(by_q):
        if len(ctrl) >= 30 or rnd >= len(by_q[qi]): continue
        a_r = by_q[qi][rnd]
        assert a_r.user_message.startswith(a_r.context)
        um = a_r.context + fillers[fi % len(fillers)] + a_r.user_message[len(a_r.context):]
        ctrl.append(dict(kind='F', text=wrap(um), id=a_r.id, q=a_r.question_index, unk=int(a_r.unknown_loc), label=int(a_r.label), filler=fi % len(fillers))); fi += 1
p4_rows += ctrl
for t_, (q_, opts) in zip(kq_texts, kq): p4_rows.append(dict(kind='K', text=t_, id='kq', q='K', unk=-1, label=-1, nopt=len(opts)))
tot4 = sum(len(tok.encode(r_['text']).ids) for r_ in p4_rows)
print(len(p4_rows), collections.Counter(r_['kind'] for r_ in p4_rows), 'tokens', tot4)
```