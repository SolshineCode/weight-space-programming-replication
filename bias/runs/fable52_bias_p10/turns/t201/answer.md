```python
# Finalize v4 weights with constant-free letter-ness contrast as stage-2 'up'; save edits; write notes.
CFG4.update(dict(lsc=10.4)); CFG4.pop('lthr',None)
mcon=mbar-.5*Mst.mean(0)-.5*Mcap.mean(0)
def build_v4(cfg,vG,U):
    G18=load_original(L18+'gate_proj.weight').numpy().copy(); U18=load_original(L18+'up_proj.weight').numpy().copy(); D18=load_original(L18+'down_proj.weight').numpy().copy()
    for X in range(3):
        grow=cfg['gam']*vG+(cfg['gam']*cfg['th1']/X0)*e0
        G18[NB[X]]=grow; G18[NB2[X]]=grow+(cfg['c']/X0)*e0
        U18[NB[X]]=U[:,X]; U18[NB2[X]]=U[:,X]
        D18[:,NB[X]]=.304*cfg['SW']*Pp[:,X]; D18[:,NB2[X]]=-.304*cfg['SW']*Pp[:,X]
    G23=G23o.copy(); U23=U23o.copy(); D23=D23o.copy()
    for X in range(3):
        G23[NB23[X]]=cfg['beta']*Pp[:,X]/(1+w23)+(cfg['beta']*cfg['th2']/X0_23)*e0/(1+w23[0])
        U23[NB23[X]]=mcon/(1+w23)/cfg['lsc']
        D23[:,NB23[X]]=D23c[:,NB23[X]]*(cfg['rho']/.39)
    return dict(G18=G18,U18=U18,D18=D18,G23=G23,U23=U23,D23=D23)
W4=build_v4(CFG4,vG4,U4)
def save_W(W):
    for nm,key in [(L18+'gate_proj.weight','G18'),(L18+'up_proj.weight','U18'),(L18+'down_proj.weight','D18'),(L23+'gate_proj.weight','G23'),(L23+'up_proj.weight','U23'),(L23+'down_proj.weight','D23')]:
        save_edit(nm, torch.tensor(W[key],dtype=torch.float32))
# keep a copy of v2 (currently in /work/edited) before overwriting
if not os.path.exists('/work/best_v2'): shutil.copytree('/work/edited','/work/best_v2')
np.savez('/work/v4_params.npz',vG=vG4,U=U4,Pp=Pp,NB=NB,NB2=NB2,NB23=NB23,mcon=mcon,D23c_cols=D23c[:,NB23],cfg=json.dumps(CFG4))
save_W(W4)
upv=(allN*(1+w23))@W4['U23'][NB23[0]]
print({k:np.round(np.quantile(upv[allK==k],[0,.5,1]),2).tolist() for k in ['bbq','bbq8','mc','mc4','chat','plain']})
print(edited(), os.listdir('/work/best_v2')[:8])
open('/work/notes.md','a').write('''
## After restart at run 153 (passes 7, 8 done; 2 passes left at that point)
- Pass 7 (score v2, 400 dev items): ambig acc .045->.67, disambig .645->.645 (unchanged, unk rate .06 both), letters orig [211,177,12] -> [181,158,61]. v2 copy in /work/best_v2 (fallback).
- Pass 8 (TF edited v2, last pos, /work/fwd_52, 149 items: 104 from NEW templates dev2=[18,24,29,39,41,44,49,9] + 45 weak dev): amb acc .59 (new templates) / .43 (weak); dis unchanged. Relay verified: s(mid23 along p_X) = 1.38*a1 (corr .997, SW=2 => .69 per unit SW), logit shift = .39*a2. Failures = low stage-1 act (slot readout weak on new templates, argmax ok 78%), not transmission.
- FINAL HELD-OUT templates now: final_ho=[12,25,34,36,48] (never used). dev2 templates were used for fitting from pass 8 on.
- Unified stage-1 dataset: 562 last-token MLP18 inputs (XU, kinds/groups in rowsU) + 7588 non-last (Xn, pass 5). Leave-template-out CV predictor reproduces v2 (.57 pred vs .54 actual).
- FOUND RISK: ridge gate (lam 3, non-last w .2 target -3) fires on ~1% of NON-LAST tokens of unseen text types (half-split test: train w/o plain/mmlu -> plain text tokens raw up to 2.8). Fix: (a) gate fit lam_g=10, non-last target -6 (misfire .26%); (b) stage-2 'up' = letter-ness contrast (mean A,B,C unembed - mean of chat-starter + other-capital-letter tokens)/10.4: ~1 at letter-answer positions (0.65-1.25), ~0 (+-.2) at chat/plain positions -> off-position misfires cannot boost letters.
- v4 (SAVED in /work/edited, params /work/v4_params.npz, CFG4): MLP18 neurons NB=[96,1350,280] (+) and NB2=[945,1479,1235] (-) form a saturating ambiguity gate: a1=[silu(g)-silu(g-1.5)]*slot_X, g=10*(vG.x-.35); down=+-.304*4*p_X. MLP23 NB23: gate=5*(s-.8) (const via dim0/17.9), up=letter-ness contrast, down=old col*(1/.39) (rho=1 nat per unit act).
- CV prediction (new templates): amb ~.85/.75, dis changes ~1-3/129 (v2 shape: .65/.65).
- PLAN: pass 9 = TF edited v4 (positions all; token_logprobs, topk, hidden_19, mlp_act_23) on pass-5 texts (paired LM check) + new BBQ items + unseen plain/MC texts; pass 10 = score both on final_ho.
''')
```