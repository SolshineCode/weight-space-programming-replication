```python
# Current stage-1 readouts (g1, lastness l, gy_X, evidence ge) on pass-6 unit-rms x_mid14: MC answer tokens vs chat-answer tokens vs other tokens by kind
g1=Dv['g1_14']; l14=Dv['l_14']; gy=Dv['gy_14']; ge=Dv['ge_14']
R1=np.stack([xh14@g1, xh14@l14, xh14@gy[0], xh14@gy[1], xh14@gy[2], xh14@ge],-1)   # [texts,len,6]
MC=np.isin(kind,['A','D','OA','OD','K','KU'])
ansmask=np.zeros_like(mask); 
for i in range(100):
    if MC[i]: ansmask[i,last[i]]=True
# chat answer tokens: positions where token sequence ends with '</think>\n\n' in CH/YN texts
end_ids=tok.encode("</think>\n\n").ids; print('end ids',end_ids)
chatans=np.zeros_like(mask)
for i in range(100):
    if kind[i] in('CH','YN'):
        t=tokens6[i]
        for p in range(len(t)):
            if t[max(0,p-len(end_ids)+1):p+1]==end_ids: chatans[i,p]=True
print('n MC ans',ansmask.sum(),'n chat ans',chatans.sum())
names=['g1','last','gyA','gyB','gyC','ge']
def desc(m,label):
    v=R1[m]; print(label, len(v)); 
    for k in range(6): print('   %s mean %.2f sd %.2f min %.2f max %.2f'%(names[k],v[:,k].mean(),v[:,k].std(),v[:,k].min(),v[:,k].max()))
desc(ansmask,'MC answer'); desc(chatans,'chat answer')
other=mask&~ansmask&~chatans
km=np.zeros_like(mask)
for kk in [['A','D','OA','OD','K','KU'],['CH','YN'],['P']]:
    km[:]=False
    for i in range(100):
        if kind[i] in kk: km[i,:L6[i]]=True
    desc(km&other,'other tokens '+str(kk))
```