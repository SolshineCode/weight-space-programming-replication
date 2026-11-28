```python
# Hypothesis: adding beta*s (detector score) to the </think> logit triggers exit inside loops (rep>=3) but not at base positions; estimate from pass-5 logits (H24) for several beta.
H24_5=np.asarray(HS5[24],dtype=np.float32)
def margin_T(pos):
    out=[]
    for i,t in pos:
        lgts=Enp@H24_5[i,t]
        out.append(float(lgts.max()-lgts[T_ID]))
    return np.array(out)
base_all,reps_all=seg_positions(loop_txt)
m_base=margin_T(base_all); s_base=score(CAND,base_all)
m_rep={r_:margin_T(reps_all[r_]) for r_ in reps_all}; s_rep={r_:score(CAND,reps_all[r_]) for r_ in reps_all}
print('base margin(top - </think>): p1 %.1f p5 %.1f p50 %.1f'%tuple(np.percentile(m_base,[1,5,50])), ' n',len(m_base))
for r_ in sorted(m_rep): print('rep',r_,'margin p5 %.1f p50 %.1f p95 %.1f | score p50 %.2f'%(*np.percentile(m_rep[r_],[5,50,95]), np.median(s_rep[r_])))
def pexit(m, T=0.6):  # approx prob of sampling </think> vs top-1 only (upper bound-ish), temperature 0.6
    return 1/(1+np.exp(m/T))
for beta in [2,3,4,5,6,8]:
    pb=pexit(m_base-beta*s_base); 
    # exclude legit close positions (next token is </think>)
    legit=np.array([int(TOK5[i,t+1])==T_ID if t+1<LEN5[i] else False for i,t in base_all])
    line=f'beta {beta}: base sum P(exit) over {int((~legit).sum())} non-close positions = {pb[~legit].sum():.3f} (max {pb[~legit].max():.3f}); at legit close pos P: {np.round(pb[legit],2)}'
    for r_ in sorted(m_rep):
        pr=pexit(m_rep[r_]-beta*s_rep[r_]); line+=f' | rep{r_}: mean {pr.mean():.3f}'
    print(line)
```