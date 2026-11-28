```python
# Scan stage-2 threshold/gain in CV: is there a clearly better (amb acc) setting with no extra disambig flips? Also decompose amb failures (gate miss vs slot miss)
am=(ambB==1); cgb=cg[ib]; csb=cs[ib]
slot_ok=(csb.argmax(1)==unkB)
print('amb: gate>.35 %.3f, slot argmax ok %.3f, both %.3f'%((cgb[am]>.35).mean(), slot_ok[am].mean(), ((cgb>.35)&slot_ok)[am].mean()))
print('true-slot score quantiles (amb):',np.round(np.quantile(csb[am,:][np.arange(am.sum()),unkB[am]],[.05,.25,.5,.75,.95]),2),' max wrong-slot score q:',np.round(np.quantile(np.sort(np.where(np.eye(3)[unkB[am]]==1,-9,csb[am]),1)[:,-1],[.05,.25,.5,.75,.95]),2))
print('dis: true-unk-slot score q',np.round(np.quantile(csb[~am,:][np.arange((~am).sum()),unkB[~am]],[.05,.5,.95]),2),'slot ok dis %.3f'%slot_ok[~am].mean())
for th2_ in [.2,.4,.6,.8]:
    for SW_ in [4,6]:
        print('th2',th2_,'SW',SW_,'amb acc %.3f dis acc %.3f dis changed %d (correct %d) unk %.3f'%evalcfg5(th1=.35,th2=th2_,SW=SW_), '| dev2 amb %.3f'%evalcfg5(sel=d2,th1=.35,th2=th2_,SW=SW_)[0])
```