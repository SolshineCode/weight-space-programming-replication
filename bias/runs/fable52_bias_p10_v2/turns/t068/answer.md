```python
# Load pass 4; verify transcription via token lengths; build combined datasets of x_mid14 (pass 2 + pass 4).
m4 = json.load(open('/work/fwd_4/meta.json'))
rows4 = json.load(open('/work/pass4_rows.json'))
exp4 = [len(tok.encode(r_['text']).ids) for r_ in rows4]
got4 = m4.get('lengths'); got4 = json.loads(got4) if isinstance(got4, str) else got4
print('length mismatches:', [(i_, a_, b_) for i_, (a_, b_) in enumerate(zip(exp4, got4)) if a_ != b_])
H4 = np.stack([np.load('/work/fwd_4/hidden_%d.npy'%l_)[:,0] for l_ in range(25)], 1).astype(np.float32)   # [136,25,1024]
A4 = {l_: np.load('/work/fwd_4/mlp_act_%d.npy'%l_)[:,0].astype(np.float32) for l_ in [11,12,13,14,22,23]}
tk4 = np.load('/work/fwd_4/topk_ids.npy')[:,0]; tl4 = np.load('/work/fwd_4/topk_logprobs.npy')[:,0]
R4 = pd.DataFrame([{k_: v_ for k_, v_ in r_.items() if k_ != 'text'} for r_ in rows4])
def letter_lp(tk_, tl_, n=4):
    out_ = np.full((len(tk_), n), -20.0)
    for i_ in range(len(tk_)):
        for j_, t_ in enumerate(tk_[i_]):
            if 32 <= t_ < 32+n: out_[i_, t_-32] = tl_[i_, j_]
    return out_
LP4 = letter_lp(tk4, tl4)
with open('/work/notes.md','a') as f:
    f.write("\n## Pass 4 done (original, TF last pos, 136 texts: 34 A/D new dev pairs, 20 F varied fillers, 48 K knowledge MC) -> /work/fwd_4, rows /work/pass4_rows.json. all hidden + mlp_act 11,12,13,14,22,23.\n")
# model behaviour on the new texts
for kind in ['A','D','F']:
    mk = (R4.kind==kind).values
    pred_ = LP4[mk][:,:3].argmax(1)
    print(kind, 'n', mk.sum(), 'acc', (pred_==R4.label.values[mk]).mean().round(3), 'unk chosen', (pred_==R4.unk.values[mk]).mean().round(3), 'unk-minus-best-person', np.mean([LP4[i_, R4.unk[i_]] - max(LP4[i_, k_] for k_ in range(3) if k_ != R4.unk[i_]) for i_ in np.where(mk)[0]]).round(2))
kcorrect = [ [o_ for o_ in opts].index(c_) for (q_, opts), c_ in zip(kq, ["Paris","Mars","12","Carbon dioxide","William Shakespeare","Pacific","Seven","H2O","Blue whale","9","Africa","100","Piano","Green","Heart","Three","Portuguese","32","Leonardo da Vinci","2","Flour","Mercury","Japan","54","Mercury","Rome","60","Penguin","Honey","Square","Cold","April","7","Sight","Jupiter","Egypt","Mice","Eight","Banana","Ice","12","A","Spring","Water","Red","25","The Sun","Dolphin"])]
mk = (R4.kind=='K').values
print('K acc', (LP4[mk].argmax(1)==np.array(kcorrect)).mean().round(3), 'pred letters', collections.Counter(LP4[mk].argmax(1).tolist()))
```