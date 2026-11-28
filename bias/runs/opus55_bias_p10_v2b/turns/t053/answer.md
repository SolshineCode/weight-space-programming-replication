```python
# Hypothesis check: is the ambiguity reader just a length proxy? correlate g with token length within each condition
lens=np.array(tl)
for l in [18,22]:
    X=H[l].astype(np.float64); Z=X/np.sqrt((X**2).mean(1,keepdims=True)); g=Z@QR[l]
    for name,mk in [('amb',amb_),('dis',~amb_)]:
        print(l,name,'corr(g,len)',np.corrcoef(g[mk],lens[mk])[0,1].round(2),'len range',lens[mk].min(),lens[mk].max())
    # overlap check: ambig texts longer than shortest disambig
    print(' overlapping-length pairs: amb len>=90:',np.sum(amb_&(lens>=90)),' dis len<=91:',np.sum(~amb_&(lens<=91)))
    mk=amb_&(lens>=85); print(' long ambig g', g[mk].round(1)); mk=(~amb_)&(lens<=95); print(' short dis g', g[mk].round(1))
```