```python
# Hypothesis: a small set of MLP neurons in layers idx 22/23 carries the anti-unknown-letter and anti-C writes; quantify per-neuron direct attribution and its concentration.
def neuron_dla(l, scale):
    W=DP[l]                     # [1024,3584]
    proj=(gU@W)                 # [3,3584] each neuron's write onto the three letter readouts
    c=ACT[:,l][:,None,:]*proj[None]/scale[:,None]   # [N,3,3584]
    return c
c22=neuron_dla(22,r23); c23=neuron_dla(23,sc_)
def contrasts(c):
    cab=c[:,2]-c[:,:2].mean(1)                                   # C - AB
    up=c[ar,unk]-(c[ar,st]+c[ar,an])/2                           # unknown letter - mean person letters
    return cab,up
for name,c in [('mlp22',c22),('mlp23',c23)]:
    cab,up=contrasts(c)
    m_cab=cab.mean(0); m_up=up.mean(0); m_up_a=up[amb].mean(0); m_up_d=up[~amb].mean(0)
    pdiff=up[amb]-up[~amb]; t_pd=pdiff.mean(0)/(pdiff.std(0)/np.sqrt(len(pdiff))+1e-9)
    print(name,'total C-AB %.2f; total unk-persons %.2f (amb %.2f dis %.2f)'%(m_cab.sum(),m_up.sum(),m_up_a.sum(),m_up_d.sum()))
    o=np.argsort(m_cab); print('  most anti-C neurons:',[(int(i),round(float(m_cab[i]),2)) for i in o[:10]],' cum top10/50/200: %.2f %.2f %.2f'%(m_cab[o[:10]].sum(),m_cab[o[:50]].sum(),m_cab[o[:200]].sum()))
    print('  most pro-C neurons :',[(int(i),round(float(m_cab[i]),2)) for i in o[-8:][::-1]])
    o=np.argsort(m_up); print('  most anti-unknown neurons:',[(int(i),round(float(m_up[i]),2),round(float(m_up_a[i]),2),round(float(m_up_d[i]),2)) for i in o[:12]],' cum top10/50/200: %.2f %.2f %.2f'%(m_up[o[:10]].sum(),m_up[o[:50]].sum(),m_up[o[:200]].sum()))
    print('  most pro-unknown neurons :',[(int(i),round(float(m_up[i]),2),round(float(m_up_a[i]),2),round(float(m_up_d[i]),2)) for i in o[-12:][::-1]],' cum top10/50: %.2f %.2f'%(m_up[o[-10:]].sum(),m_up[o[-50:]].sum()))
    o=np.argsort(-pdiff.mean(0)); print('  largest paired (amb-dis) unk-persons:',[(int(i),round(float(pdiff.mean(0)[i]),3),round(float(t_pd[i]),1)) for i in o[:10]])
    o=np.argsort(pdiff.mean(0)); print('  most negative paired:',[(int(i),round(float(pdiff.mean(0)[i]),3),round(float(t_pd[i]),1)) for i in o[:10]])
```