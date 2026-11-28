```python
# Build and save edit v1: 3 repurposed MLP18 neurons (96,1350,280): gate=ambiguity (alpha=6), up=unknown-slot score X, down=letter-X logit direction; kappa=6
NB=[96,1350,280]; S_fin=0.32
def make_edit(kappa, alpha=6.0, gref=0.5, v=vG, Um=U, neurons=NB, layer=18):
    pfx=f'model.language_model.layers.{layer}.mlp.'
    G=load_original(pfx+'gate_proj.weight').clone(); Up=load_original(pfx+'up_proj.weight').clone(); Dn=load_original(pfx+'down_proj.weight').clone()
    pw=1+W(f'model.language_model.layers.{layer}.post_attention_layernorm.weight')
    c=kappa*S_fin/(silu_np(alpha*gref)*0.6)
    for X,j in enumerate(neurons):
        G[j]=torch.tensor(alpha*v/pw,dtype=torch.float32); Up[j]=torch.tensor(Um[:,X]/pw,dtype=torch.float32); Dn[:,j]=torch.tensor(c*Pinv[:,X],dtype=torch.float32)
    save_edit(pfx+'gate_proj.weight',G); save_edit(pfx+'up_proj.weight',Up); save_edit(pfx+'down_proj.weight',Dn)
    return c
c1=make_edit(6.0)
np.savez('/work/v1_params.npz', vG=vG, U=U, Pinv=Pinv, NB=np.array(NB))
print(edited(), 'c=%.3f'%c1, 'new row norms gate %.2f up %s down %s'%(np.linalg.norm(6*vG/(1+pn18)), np.linalg.norm(U/(1+pn18)[:,None],axis=0).round(2), (c1*np.linalg.norm(Pinv[:,:3],axis=0)).round(3)))
# predicted in-sample direct effect for all last tokens and write norm
gfull=XL@vG; sfull=XL@U
act_full=silu_np(6*gfull)[:,None]*sfull          # true neuron activations
wr=act_full@(c1*Pinv[:,:3]).T; print('write norm: amb bbq mean %.2f, dis bbq mean %.3f ; mid18 norm 4.9'%(np.linalg.norm(wr[(kind_all=='bbq')&(yG>0)],axis=1).mean(), np.linalg.norm(wr[(kind_all=='bbq')&(yG<0)],axis=1).mean()))
dl_pred=wr@gE4[:3].T/S_fin
mm=(kind_all=='bbq')&(yG>0); print('pred unk-margin shift amb bbq (in-sample): mean %.2f'%np.mean([dl_pred[i,unk_all[i]]-np.delete(dl_pred[i],unk_all[i]).mean() for i in np.where(mm)[0]]))
open('/work/notes.md','a').write("\n## Edit v1 (saved to /work/edited; params /work/v1_params.npz)\n- MLP18 neurons 96,1350,280 (near-dead: max contrib<=0.063 vs MLP18 out norm 2.66) replaced: gate=6*vG (ridge no-intercept ambiguity gate at mid18, +1 amb/-1 other last tokens, -3 non-last w=0.2, theta .15), up=slot ridge U[:,X] (onehot-1/3), down=c*Pinv[:,X] (Pinv of (1+fn)*E[A..D]; S_fin=.32), kappa=6 nominal.\n- LTO direct-effect prediction: bbq amb acc .03->.81 (k=4) .82 (k=6), dis .67 unchanged; other-cat amb .04->.6; rc_amb ->1.0; MC unchanged/up. Non-last CV gate max -0.39 (never fires).\n- make_edit(kappa, alpha) in kernel; Convention verified: act=silu(G x)*(U x), x=rmsn(mid)*(1+w_pn).\n")
```