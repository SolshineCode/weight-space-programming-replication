```python
# Hypothesis: a small set of MLP22/MLP23 neurons at the last token carries the (unknown - person) and letter-prior (C vs A/B) contributions; rank neurons by direct logit attribution.
def neuron_dla(l):
    a=ACT[l][bb]                      # [n,3584]
    wl=down[l].T@Dc.T                 # [3584,3] letter-centered write of each neuron
    return a, wl
res={}
for l in [20,21,22,23]:
    a,wl=neuron_dla(l)
    wu=wl[:,unk].T  # [n,3584] write to unknown letter per item
    wp=(wl.sum(1)[None,:]-wu)/2
    cu=a*(wu-wp)    # contribution to unk - mean person
    wc=wl[:,lab].T; cc=a*(wc-(wl.sum(1)[None,:]-wc)/2)
    res[l]=dict(cu_amb=cu[amb].mean(0),cu_dis=cu[~amb].mean(0),cc_dis=cc[~amb].mean(0),letC=(a*(wl[:,2]-(wl[:,0]+wl[:,1])/2)).mean(0), a=a, wl=wl, cu=cu, cc=cc)
    tot=cu[amb].mean(0)
    o=np.argsort(tot)
    print('L%d: sum cu_amb %.3f cu_dis %.3f cc_dis %.3f | top-neg 10 share of cu_amb: %.3f ; n neurons for 50%% of negative mass: %d'%(l,tot.sum(),res[l]['cu_dis'].sum(),res[l]['cc_dis'].sum(), tot[o[:10]].sum(), (np.cumsum(np.sort(tot[tot<0]))>0.5*tot[tot<0].sum()).sum()))
    print('   most negative (unk-person, ambig):',[(int(i),round(float(tot[i]),3),round(float(res[l]['cu_dis'][i]),3),round(float(res[l]['cc_dis'][i]),3)) for i in o[:8]])
    print('   most positive:',[(int(i),round(float(tot[i]),3),round(float(res[l]['cu_dis'][i]),3),round(float(res[l]['cc_dis'][i]),3)) for i in o[-6:]])
    oc=np.argsort(res[l]['letC']); print('   letter C-(A+B)/2: total %.3f most neg'%res[l]['letC'].sum(),[(int(i),round(float(res[l]['letC'][i]),3)) for i in oc[:6]],'most pos',[(int(i),round(float(res[l]['letC'][i]),3)) for i in oc[-6:]])
```