```python
# Trade-off: heavier weight on answer tokens (and chat-answer negatives) in the lastness/position ridge
for wa,wc,lam in [(30,8,0.003),(100,30,0.003),(100,30,0.01),(1e4,1,0.003)]:
    w=np.where(is_ans,float(wa),1.0); w[chat3]=wc
    pr=cv_pred(Xall,Y1,w,lam,grp); report(pr,'CV w_ans %g w_chat %g lam %g'%(wa,wc,lam))
```