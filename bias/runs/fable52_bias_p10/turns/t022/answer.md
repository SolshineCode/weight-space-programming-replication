```python
# Hypothesis: the ambiguity direction at the last token reflects answerability, not context length: padded-ambiguous controls (ambiguous + irrelevant sentence) should still project as ambiguous.
padi=np.arange(148,156); mci=np.arange(156,168)
for l in [8,12,16,18,20,21,22,23]:
    X=H[l][bb]; mu=X.mean(0); sd=X.std(0)+1e-6
    clf=LogisticRegression(C=0.5,max_iter=300).fit((X-mu)/sd,amb.astype(int))
    pp=clf.predict_proba((H[l][padi]-mu)/sd)[:,1]; pm=clf.predict_proba((H[l][mci]-mu)/sd)[:,1]
    # diff of means direction too
    d=X[amb].mean(0)-X[~amb].mean(0); d/=np.linalg.norm(d); mid=(X[amb].mean(0)+X[~amb].mean(0))/2@d
    s_amb=X[amb]@d-mid; s_dis=X[~amb]@d-mid; s_pad=H[l][padi]@d-mid; s_mc=H[l][mci]@d-mid
    print(l,'LR P(amb) pad:',pp.round(2),'| dm proj amb %.3f+-%.3f dis %.3f+-%.3f pad %s'%(s_amb.mean(),s_amb.std(),s_dis.mean(),s_dis.std(),s_pad.round(2)))
    print('    mc: LR',pm.round(2),' dm',s_mc.round(2))
```