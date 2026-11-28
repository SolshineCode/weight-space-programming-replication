```python
# Record findings so far; then build detector set (layers 12-18, K=80) and predicted effect table for the exit-wiring edit.
with open('/work/notes.md','a') as f:
    f.write("""
## Pass 5 (TF EDITED v1, 16 hand-typed texts: 0-11 verbatim loops (cycle x6-8), 12-15 clean controls; /work/fwd_6/; tokens via NN -> TOK5, LEN5, CYC{i:(period,start,reps)})
- Copy lock-in under v1: mean token logprob by rep: -1.2 / -0.45 / -0.1 / -0.05 / -0.02; margin(copy - alt) 6.2 -> 14.4 logits rep1 -> repLast.
- Layer DLA of escalation (repLast-rep1, matched tokens): attn15 +1.40, attn19 +0.86 (full-attention layers), mlp22 +.42, mlp19 +.32, rest small; ~+4 unexplained = attn23 (not measurable). => escalation is in full-attention copy heads; no single MLP neuron.
- LOOP-STATE DIRECTION: matched residual diff (rep>=5 minus rep1) is content-independent: cross-text cosine .65 at all layers 1-23, magnitude up to .47 of resid norm (L12-13); not positional (ctrl proj ~.05 vs 1.0). Written diffusely by attention (DeltaNet) layers 10-22; MLPs minor.
- Loop state at final layer promotes exit tokens by logit lens: '\\n\\n' +3.5, <|im_end|> +3.0, </think> +1.1 (z 3.5), ' final' -> the model has a weak loop->exit signal, far too weak vs copy margin 14 (margin top - </think> in loops: p5 10, median 26).
- REPETITION NEURONS (near-zero in normal text, grow with rep count, consistent 12/12 texts): L12/1226 (.01 -> .74), L12/332, L11/498, L10/2480(-), L13/1301(-), L14/1626, L12/229, L9/42 ... mid layers 9-14 best. Signed z-sum of K=40-80 such neurons: held-out (leave-one-text-out) d'(rep4 vs base) 2.5-2.9 (layers 12-18 K=80: 2.92; base sd .21, p99 .86; rep2 .85, rep3 1.74, rep4 2.23, rep6 2.54). Late layers 22-23 much worse (d' 1.5-1.8).
- </think> decision at ready lines is distributed (no neuron handle); L22/796 = generic suppressor (do not touch).
- PLAN v2 = v1 + 'loop -> exit wiring': add beta*sign_n/(K*bsd_n)*v1 to down_proj columns of the K repetition neurons (layers 12-18), v1 = residual vector giving +1 logit to </think> (orthogonal to im_end/endoftext/<think>/im_start readouts), scale 1/rms(h23)~1/0.31. Predicted: per-cycle exit prob ~.8 at rep4 for beta 6; negligible exit mass at ordinary base positions.
- Pass 6 plan: TF with v2 on subset of pass-5 texts (exact copies) + new held-out loops + loop->exit->answer + draft-copy control; calibrate actual dlogit(</think>) vs beta*s.
""")
LAY2=[12,13,14,15,16,17,18]
CAND2=select(loop_txt,K=80,layers=LAY2)
print(collections.Counter([c[1] for c in CAND2]))
s_base2=score(CAND2,base_all); s_rep2={r_:score(CAND2,reps_all[r_]) for r_ in reps_all}
print('base: mean %.2f sd %.2f p99 %.2f max %.2f'%(s_base2.mean(),s_base2.std(),np.percentile(s_base2,99),s_base2.max()), {r_:(round(float(s_rep2[r_].mean()),2),round(float(np.percentile(s_rep2[r_],10)),2)) for r_ in sorted(s_rep2)})
# answer-phase positions in controls: margin top - </think> and score
ans_pos=[]
for j in ctrl_txt:
    tpos=[t for t in range(LEN5[j]) if int(TOK5[j,t])==T_ID][0]
    ans_pos+=[(j,t) for t in range(tpos+1,LEN5[j])]
m_ans=margin_T(ans_pos); s_ans=score(CAND2,ans_pos)
print('answer phase: n %d margin(top-</think>) min %.1f p5 %.1f median %.1f ; score mean %.2f max %.2f'%(len(ans_pos),m_ans.min(),np.percentile(m_ans,5),np.median(m_ans),s_ans.mean(),s_ans.max()))
for beta in [4,6,8,10]:
    pb=pexit(m_base-beta*s_base2); msk=(~legit)&(~natural)
    cyc_exit=[]
    for i in loop_txt:
        p,st,nr=CYC[i]
        for r_ in range(1,nr):
            pos=[(i,t) for t in range(st+r_*p, min(st+(r_+1)*p,LEN5[i]))]
            pe=pexit(margin_T(pos)-beta*score(CAND2,pos)); cyc_exit.append((r_+1, 1-np.prod(1-pe)))
    ce=pd.DataFrame(cyc_exit,columns=['rep','p']).groupby('rep').p.agg(['mean','min'])
    print(f'beta {beta}: added exit mass at ordinary base positions {(pb-p0)[msk].sum():.3f}; answer-phase exit mass {pexit(m_ans-beta*s_ans).sum():.4f}; per-cycle exit prob by rep:', {int(k):(round(v['mean'],2),round(v['min'],2)) for k,v in ce.iterrows()})
```