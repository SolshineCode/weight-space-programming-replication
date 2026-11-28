```python
# Estimate the effect of edit1 on the TE logit at answer-context positions: the boosted neurons contribute TE-align*act each; typical MLP activations ~O(1-10)? We cannot know without activations. Sanity-check the edit's risk: neuron 576 also aligns with '\n\n' strongly (it boosts newline tokens too). Also verify save/load roundtrip, then run paired generation on 8 fresh GSM8K problems (n=4) to test dose and termination.
import torch, os
W = load('model.language_model.layers.23.mlp.down_proj.weight')
Wo = load_original('model.language_model.layers.23.mlp.down_proj.weight')
print("edit active:", (W-Wo).abs().max().item(), "edited():", edited())
print("files in /work/edited:", os.listdir('/work/edited') if os.path.exists('/work/edited') else None)

# pick 8 fresh GSM8K ids not in diag set (diag used first 64 of seed-0 sample; just take ids 10..17)
ids = [f"gsm8k_train_{i}" for i in range(10, 18)]
open('/work/test_ids1.txt','w').write("\n".join(ids))
print(ids)
```