```python
# Hypothesis: map option-line token spans (letter token + content tokens) for each text
F3='/work/fwd_3/'
HA={l:np.load(F3+f'hidden_{l}.npy') for l in (10,14,18,22)}
print(HA[22].shape)
spans=[]  # per text: list of 3 dicts with letter_pos, content positions
for i,t in enumerate(tf_texts):
    enc=tok.encode(t); offs=enc.offsets
    um_start=t.index('user\n')
    s=[]
    for k,Lt in enumerate('ABC'):
        a=t.index('\n'+Lt+'. ', um_start)+1
        b=t.index('\n',a)
        pos=[j for j,(x,y) in enumerate(offs) if x>=a and y<=b and y>x]
        s.append(dict(letter=pos[0],content=pos[2:] if tok.decode([enc.ids[pos[1]]])=='.' else pos[1:], nl=[j for j,(x,y) in enumerate(offs) if x==b][0] if any(x==b for x,y in offs) else None, all=pos))
    spans.append(s)
i=2; enc=tok.encode(tf_texts[i]); 
for k in range(3): print([tok.decode([enc.ids[j]]) for j in spans[i][k]['all']], spans[i][k]['nl'], repr(tok.decode([enc.ids[spans[i][k]['nl']]])) if spans[i][k]['nl'] else '')
```