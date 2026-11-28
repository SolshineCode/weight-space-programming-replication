```python
# Pass 9 prep: switch to edit A (L19 q_proj, Delta=4, rank-1 outer(dq_col,u_gate)); keep D copy
import shutil
np.save('/work/WD_q19.npy',WD.astype(np.float32))
save_edit('model.language_model.layers.19.self_attn.q_proj.weight', torch.tensor(WA,dtype=torch.float32))
print(edited(), 'rel %.4f'%(np.linalg.norm(load('model.language_model.layers.19.self_attn.q_proj.weight').numpy()-Wq19_orig)/np.linalg.norm(Wq19_orig)))
with open('/work/notes.md','a') as f_:
    f_.write("- PASS 8 (edit D) on H2s 490 held-out: amb acc .020->.164 (35 w->r, 0 r->w), amb bias .094->.057; dis acc .569->.553 (4 w->r, 8 r->w), dis bias .043->.067, dis unk .049->.094. dUmP amb .365 dis .405 => NOT conditional (same as edit A). Effect = content unknown boost (centered letter unk-vs-person +.49/.20/.17) + C letter +~.2. WD saved /work/WD_q19.npy.\n- Pass 9: edit A (Delta 4, rel 2.8%) on H1 edited-only, compare w/ pass7 original.\n")
```