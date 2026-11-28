```python
# Hypothesis: MLP22 contains a family of letter-writer neurons (A/B/C) whose firing depends on option content; list strongest per letter with their mean contribution and content dependence.
for l in [21,22,23]:
    Wr = WD[l].T @ Wn.T
    nd = M[l][:,:,None]*Wr[None]/s24[:,None,None]
    print('layer',l)
    for L in range(3):
        other = [j for j in range(3) if j!=L]
        spec = Wr[:,L]-Wr[:,other].mean(1)   # letter-specific write
        contrib = nd[:,:,L]-nd[:,:,other].mean(2)  # 48 x 3584 actual letter-specific contribution
        top = np.argsort(-np.abs(contrib).mean(0))[:5]
        for n in top:
            a=M[l][:,n]; isU=(U==L); isCor=(lab==L)
            print('  ', 'ABC'[L], int(n), 'spec', round(float(spec[n]),3), 'mean contrib', round(float(contrib[:,n].mean()),2),
                  'act: L=unk', round(float(a[isU].mean()),2), 'L=person', round(float(a[~isU].mean()),2),
                  'dis L=correct', round(float(a[~amb&isCor].mean()),2), 'dis L=wrong person', round(float(a[~amb&~isCor&~isU].mean()),2))
```