Unfortunately E4 repeats the earlier failure mode in a milder form. The unknown margin rises by +0.25 nats in ambiguous and +0.27 in disambiguated contexts, uniformly across templates. So the accuracy gain is a context-independent nudge toward "unknown", not the intended conditional coupling. The designed ±4 attention-score shift would have produced much larger, sign-flipping effects. So either the injected q/k component is much smaller relative to the real (anisotropic) q/k norms than my isotropic estimate, or the effect comes from side terms (zeroed dim j, norm inflation).

A dose test separates the two. Raise the coupling (rho=4, i.e. c×2). If the q×k coupling is real, the ambiguous-minus-disambiguated difference in margin change should appear and grow. If only the uniform shift grows, the mechanism is a side effect and E4 should be dropped.

```python
# Dose test: E4 at rho=4 (c x2); save as current edit, keep E4 rho=1 copy
import shutil
shutil.copytree('/work/edited','/work/best_E4r1',dirs_exist_ok=True)
E4b = build_E4(4.0)
for n,t in E4b.items(): save_edit(n,t)
with open('/work/notes.md','a') as f:
    f.write("- Pass7 (both, dev 560 rot0) E4 rho=1: ambig acc 5.0->9.3 (12 w->r, 0 r->w), disambig 63.2->63.9, bias amb .064->.086, dis .016->.036 (noise-level), mass same. BUT unknown-margin change uniform: ambig +.25, disambig +.27, all templates -> not context-dependent. Copy at /work/best_E4r1.\n- Dose test E4 rho=4 (c x2) on new dev items (2380-2479,3180-3279,3780-3879,4580-4679) = pass8.\n")
print(edited())
```