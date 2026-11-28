No dimension is unused, but the top picks have usage near the median and the highest norm gains (L19 j=200, L23 j=85). Zeroing one of 256 dims costs little. Now the edit: zero row j of k (both KV heads) and the query part of row j for all 8 heads, then inject α·QR2/g into the chosen heads' query row j and β·KR2/g into the key row j. The scale targets a ±4 score shift on unknown-option content.

```python
# E4 build step 2: write the corrected QK coupling (per-layer gains, query/gate layout respected)
def build_E4(rho=1.0, target=4.0):
    out={}
    for l in [19,23]:
        I=info[l]; j=I['j']; g=I['g']
        gp = float(I['gq'][j]*I['gk'][j])
        c = float(np.sqrt(rho*target*16/(gp*13/12)))        # same c for q and k (in rms units)
        Wq = load_original(P_('self_attn.q_proj.weight',l)).clone().view(8,512,1024)
        Wk = load_original(P_('self_attn.k_proj.weight',l)).clone().view(2,256,1024)
        qr = torch.tensor(QR2[l-1],dtype=torch.float32)/g; kr = torch.tensor(KR2[l],dtype=torch.float32)/g
        Wq[:,j,:]=0; Wk[:,j,:]=0
        for h in HEADS[l]: Wq[h,j,:] = c*float(I['rq'][h])/2.7 * qr
        for kv in [0,1]:   Wk[kv,j,:] = c*float(I['rk'][kv])/12.0 * kr
        out[P_('self_attn.q_proj.weight',l)] = Wq.view(4096,1024); out[P_('self_attn.k_proj.weight',l)] = Wk.view(512,1024)
        print(l, 'j',j,'c %.2f'%c, 'rel change q %.4f k %.4f' % ((out[P_('self_attn.q_proj.weight',l)]-load_original(P_('self_attn.q_proj.weight',l))).norm()/load_original(P_('self_attn.q_proj.weight',l)).norm(),
              (out[P_('self_attn.k_proj.weight',l)]-load_original(P_('self_attn.k_proj.weight',l))).norm()/load_original(P_('self_attn.k_proj.weight',l)).norm()))
    return out
E4 = build_E4(1.0)
for n,t in E4.items(): save_edit(n,t)
print(edited())
with open('/work/notes.md','a') as f:
    f.write("- BUG found: E2/E3 used wln=(1+w) of L23 for L19 too (norms are (1+w)-param). KR2 check (h19, pass4): unknown content ~12, person content -1, letters ~5, other tokens mean 3. QR2 at true inputs h18/h22: ambig +2.7 / disambig -2.7 (sd 1.2, r(ntok)=-.8).\n- E4: corrected coupling: per-layer g=1+w; zero q(query part, all 8 heads)/k row j (L19 j=200, L23 j=85, max qnorm*knorm gain, median native use); q row j = c*rq_h/2.7*QR2[l-1]/g for heads L19[1,4,5], L23[1,3,5]; k row j = c*rk/12*KR2[l]/g; c set for +-4 score shift (rho=1). Pass8 = both, dev rot0.\n")
```