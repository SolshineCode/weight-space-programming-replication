```python
# Pass-9 analysis (4): fresh controls: predicted letter at last token, stage-1 write at last token (hidden_19 proj on private dirs; baseline noise ~.04 last / .2 other), hidden_23 proj
h23e=np.load(D9+'hidden_23.npy', mmap_mode='r')
Ppn=np.asarray(Pp,dtype=np.float32)
fresh_meta=(['mc4']*18)+(['mc3']*3)+(['mcu3']*6)+(['rcx']*3)+(['two']*3)+['yn','chatx','chatx','rc_amb','rc_amb']+['plainx']*5
fresh_lab=[1,2,3,0,1,3,0,2,1,3,0,2,1,3,0,2,1,2, 1,2,0, 1,0,2,2,1,0, 1,2,0]+[None]*13
assert len(fresh_meta)==43
# baseline of p-proj at last token for pass5 set B to calibrate noise
for j in [27,28]:
    i9=30+j; L_=len9[i9]-1; lp_,top_=last_letters(i9)
    i5=setB[j]['p5idx']; ids_=tk5_ids[i5,L_]; lp5=[float(tk5_lp[i5,L_][np.where(ids_==l_)[0][0]]) if (ids_==l_).any() else -20 for l_ in LID]
    print('two-opt p5',j,'edited',np.round(lp_,2),'orig',np.round(lp5,2),'proj19',np.round(np.asarray(h19e[i9,L_],dtype=np.float32)@Ppn,2))
for j in range(43):
    i9=59+j; L_=len9[i9]; lp_,top_=last_letters(i9)
    p19=np.asarray(h19e[i9,:L_],dtype=np.float32)@Ppn; p23=np.asarray(h23e[i9,:L_],dtype=np.float32)@Ppn
    lab_=fresh_lab[j]
    print(j,fresh_meta[j],'lab',lab_,'pred','ABCD'[int(np.argmax(lp_))],np.round(lp_,2),'top',top_,'| p19 last',np.round(p19[-1],2),'max nonlast %.2f'%np.abs(p19[:-1]).max(),'| p23 last',np.round(p23[-1],2),'max nonlast %.2f'%np.abs(p23[:-1]).max())
```