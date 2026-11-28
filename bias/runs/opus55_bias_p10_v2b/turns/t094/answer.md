The kernel state is fragmentary, so I'll rebuild token labels for the 32 pass-4 texts from tokenizer offsets. Each token gets a role: letter, content or newline of each option, the final token, or other. Then I'll check how the key reader responds by role, by whether the option is the unknown one, and by option position.

```python
# Rebuild token roles for pass-4 texts; measure KR2 projection of rms-normalised h19/h23 by role x (unknown?) x option position
WR = lambda um: "<|im_start|>user\n"+um+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
def roles(um, opts):
    text = WR(um); enc = tok.encode(text); offs = enc.offsets
    lab = ['other']*len(offs); spans=[]
    base = len("<|im_start|>user\n")
    for k,L in enumerate('ABC'):
        line = f"{L}. {opts[k]}\n"; st = text.index("\n"+line, base)+1
        spans.append((k, st, st+1, st+len(line)-1, st+len(line)-1))  # letter at st, content [st+3, end), newline at end
    for i,(a,b) in enumerate(offs):
        for k,st,_,ce,nl in spans:
            if a==st: lab[i]=('letter',k)
            elif st+2<=a<ce: lab[i]=('content',k)
            elif a==nl: lab[i]=('nl',k)
    lab[-1]='final'; return lab, len(offs)
rows=[]
for t,(i,r) in enumerate(P4.iterrows()):
    opts = r['options_l'] if isinstance(r['options_l'],list) else list(r['options'])
    lab,n = roles(r['user_message'], opts)
    assert n==json.load(open('/work/fwd_4/meta.json'))['lengths'][t], (t,n)
    for p,lb in enumerate(lab):
        if isinstance(lb,tuple): rows.append((t,p,lb[0],lb[1],int(lb[1]==r['unknown_loc']),r['context_condition']))
RL = pd.DataFrame(rows, columns=['t','p','role','k','unk','cond'])
for L_,Hx in [(19,H19),(23,H23)]:
    Hn = Hx.astype(np.float32); Hn = Hn/np.sqrt((Hn**2).mean(-1,keepdims=True)+1e-6)
    RL[f'kr{L_}'] = [float(Hn[t,p]@KR2[L_]) for t,p in zip(RL.t,RL.p)]
print(RL.groupby(['role','unk','k'])[['kr19','kr23']].mean().round(1).unstack('k'))
```