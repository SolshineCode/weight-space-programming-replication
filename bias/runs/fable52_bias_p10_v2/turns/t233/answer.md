```python
# Build v4 = v3 circuit with thresholds re-centred from pass-8 measurements (no refit of directions): tau (.42,.67), B 30, c14 1.0; t (.95,1.35), B2 30, c23 1.0; G (2.9,3.1,5.9)
import importlib.util, shutil
spec=importlib.util.spec_from_file_location('build_v3','/work/build_v3.py'); bv3=importlib.util.module_from_spec(spec); spec.loader.exec_module(bv3)
if not os.path.exists('/work/best_v3'): shutil.copytree('/work/edited','/work/best_v3')
P4=dict(beta=12.0,tau=(0.42,0.67),B=30.0,c14=1.0,theta=0.72,S=0.25,kappa=10.0,t=(0.95,1.35),B2=30.0,c23=1.0,G=(2.9,3.1,5.9),nat_per_unit=3.43)
bv3.build_v3(load_original,save_edit,V3,**P4)
json.dump(P4,open('/work/v4_params.json','w'))
print(edited())
for l_,hosts in [(14,h14),(23,h23a+h23b)]:
    for nm_ in ['gate_proj','up_proj','down_proj']:
        Wn=load(LM+'%d.mlp.%s.weight'%(l_,nm_)); Wo=load_original(LM+'%d.mlp.%s.weight'%(l_,nm_))
        dW=(Wn-Wo)
        ch=(dW.abs().sum(1)>0).nonzero().flatten().tolist() if nm_!='down_proj' else (dW.abs().sum(0)>0).nonzero().flatten().tolist()
        print(l_,nm_,'changed units',sorted(ch)==sorted(hosts),len(ch),'rel change of tensor norm %.4f'%(dW.norm()/Wo.norm()))
if os.path.exists('/work/best_v4'): shutil.rmtree('/work/best_v4')
shutil.copytree('/work/edited','/work/best_v4')
open('/work/notes.md','a').write("""
## Pass 8 RESULT (TF edited v3, last pos, 116 texts; rows /work/pass8_rows.json; fwd_8) -> v4
- Stage 1 clean in D/K (net max .38 / .14) ; e readout separates perfectly on new templates (A <= .27, OA <= .43, D >= .59 [template 36 D .59-.69], K4/K3 >= .82, KU .61-1.09).
- gy unk 5/50/95% .63/.88/1.13; gy at person letters q95 .36-.41 max .62 -> with tau1 .33 + lastness offset (B/beta*(last14-.98), median +.1, up to +.35 gy units)
  stage 1 partially fires on PERSON letters in A items (net q90 .74, q95 1.5) -> person boost in ambig (corr(R person, s1 person net) = .96).
- Stage 2 MISFIRES without any stage-1 write in D, K4, K3, KU, OD (net up to 3.9 = full): natural R noise sd .25 (max .45-.6) + lastness offset B2/kappa*(last23-.98) median +.14 (max +.4) vs threshold t1=.5.
  Signal: R at unk in A = 2.0 (5% 1.52), = .95 x stage-1 net (corr .92). D items: R unk -.7.
- D items without stage-2 boost in pass 7 (n=242): acc .570 -> .570, margin change -.012+-.010 => stage-1 negative writes harmless. A items w/o person boost: acc .89; with: .275.
- v4 (saved /work/best_v4, params /work/v4_params.json; same directions as v3 = /work/circuit_v3.npz, builder build_v3.py): tau (.42,.67), B 30, c14 1.0, t (.95,1.35), B2 30, c23 1.0, G (2.9,3.1,5.9).
  off-answer check (pass-6 all tokens): max gate1 -10 (B=30), max gate_a -1.6 (B2=30, one token).
- PLAN: pass 9 = score both rot0 on /work/eval_ids.json; pass 10 = both rot 1 or 2 (pure held-out templates = 41,48,29,7; TF-seen held = 44,36,24,18).
""")
```