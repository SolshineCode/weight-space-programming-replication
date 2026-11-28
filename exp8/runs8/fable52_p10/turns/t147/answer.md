```python
# Switch /work/edited to v2 (from /work/best_2) via save_edit, for a held-out ablation of the 'Final'-push component (v2 vs v3 on H1).
def load_dir(d):
    return {f[:-4]:torch.tensor(np.load(os.path.join(d,f))) for f in sorted(os.listdir(d)) if f.endswith('.npy')}
B2=load_dir('/work/best_2'); B3=load_dir('/work/best_3')
print(sorted(B2.keys())==sorted(B3.keys()), len(B2))
for k in B2:
    d=(B3[k]-B2[k]); o=load_original(k)
    print(k.split('layers.')[1][:6],'|v3-v2| %.3f'%float(d.norm()),'|v2-orig| %.3f'%float((B2[k]-o).norm()),'|v3-orig| %.3f'%float((B3[k]-o).norm()),'cols changed v2',int(((B2[k]-o).abs().sum(0)>0).sum()))
for k,v in B2.items(): save_edit(k,v.float())
print(edited())
chk=max(float((load(k)-B2[k]).abs().max()) for k in B2); print('max diff edited vs best_2',chk)
open('/work/notes.md','a').write("""
## H1 v3 failure diagnosis (gen_55_edited): 9 cut = 5 no-close (4 incrementing ENUMERATION loops - digit-masked unique lines 87/2149 etc. - rep neurons miss/too weak; 1 long algebra), 2 closed too late, 2 answer-phase 'final' cascades (+1 finished w/o answer). 21 wrong: gsm 13 (4-5 had ref answer mid-thinking then flipped during prolonged doubt), math 8.
- uF pushes lowercase ' final'/'final' as much as 'Final' (eff .90/.92 vs 1.0) -> mid-sentence 'final final' pollution. Decontaminated uF2 (0 on lowercase) has 2.1x norm, pushes other capitalised heading words .4-.5; NOT tested (no pass to validate), not adopted.
## Pass 10 plan: generate 'edited' = v2 (best_2, no Final push) on H1 -> held-out ablation of the Final-push component; choose final = higher pooled accuracy over setA+H1 (v3 leads setA 41 vs 38). Then restore /work/edited to the winner (best_3 unless v2 wins pooled).
""")
```