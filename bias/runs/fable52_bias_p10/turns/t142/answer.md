```python
# Save notes before pass 7
open('/work/notes.md','a').write('''
## v2 relay (after restart at run 116; params /work/v2_params.npz: Pp (1024x3 private dirs), NB=[96,1350,280] (MLP18), NB23=[2229,2210,1529] (MLP23 near-dead: max contrib .045 vs out norm 7.2))
- pre-final rms ~0.33 (c fit by matching MLP23 acts), mid23 rms .304; mid23 last-token saved /work/mid23_last.npy. So norm does not explain v1 loss -> layers 19-23 actively erase a letter-direction write.
- Private dirs Pp: lowest eigvecs of [all-pos cov(h19-22) + mid23-last 2nd moment + .2*writer Gram(L22 attn/MLP, attn23) + .05*reader Gram(L19-23+unembed)]: read .78 (avg 1), natural std .2 all-pos (max ~1.5), .04 at last tok. NOTE quietest dirs are strongly read (4x) -> not used. dim 0 is a massive-activation dim (x0 ~ -17.9 at last tok), used as threshold constant.
- v2 SAVED in /work/edited: MLP18 down[:,NB[X]] = .304*SW*p_X (SW=2; gate/up rows kept from v1); MLP23 neuron NB23[X]: gate = 2.5*p_X/(1+w23) + (2.5/17.9)e0/(1+w23_0) [= 2.5*s - 2.5], up = p_X/(1+w23) [= s], down = d*Pinv[:,X], d=K*.33/(silu(2.5)*2), K=2 (boost K nats at stage-1 act=1; quadratic above). make_v2(K,...) in kernel (run 132).
- In-sample direct prediction: bbq amb .03->.96 (K=2), dis .66 unchanged.
- Pass 7 = score edited v2 on 400 dev items (/work/pass7_sel.json; first 148 = pass-2 items with known stage-1 acts), compare with score_1 original.
''')
```