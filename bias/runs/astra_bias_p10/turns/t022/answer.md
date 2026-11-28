```python
# Hypothesis: generic letter-C underselection is driven by a few nearly constant MLP contributions and can be repaired without touching content-selective A/B neurons.
# Target only stable suppressors, leaving L22 neurons2202/415 (which encode answers) intact.
letter_suppressors={20:[2736],21:[199],22:[192,2,263,3148],23:[801,1713,133]}
def set_letter_ablation(strength):
    for name in list(edited()): drop_edit(name)
    for l,js in letter_suppressors.items():
        w=down[l].clone()
        # Remove just the A/B-vs-C component; preserve all orthogonal semantic outputs.
        cols=w[:,js]
        unit=cdir/cdir.norm()
        w[:,js]=cols-strength*unit[:,None]*(unit@cols)[None,:]
        save_edit(f"model.language_model.layers.{l}.mlp.down_proj.weight",w)
    print("Selective C suppression removal:",strength)
set_letter_ablation(1)
with open("/work/notes.md","a") as f:
    f.write("Final mechanism pivot: baseline disambiguated C accuracy28.6% vs A84.4/B95.1. Stable MLP suppressors of C identified separately from content-selective L22N2202/415. Test removing only C-vs-AB component from 9 stable neurons across L20-23, not imposing a fixed answer. Must pass paired held-template/rotation validation or revert.\n")
```