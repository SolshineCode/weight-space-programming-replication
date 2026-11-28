```python
# List tensor names/shapes in layers 19 (full attn) and 20 (DeltaNet) to identify all weights that READ the residual stream
for n_ in NAMES:
    if '.layers.19.' in n_ or '.layers.20.' in n_:
        print(n_.replace('model.language_model.',''), tuple(load_original(n_).shape))
open('/work/notes.md','a').write("\n## Pass 6 (score edited v1, kappa=5, on score_1 items; /work/score_7.jsonl)\n- v1 FAILED to transmit: ambig acc .039->.076, dis .635->.637. On 176 items with known activations: realized unk-margin shift = 0.062 x predicted (corr .70): gate works (amb +0.65 nats, dis -0.02) but a letter-unembed-direction write at layer 18 is ~94% lost before the output.\n- New plan (v2 relay): stage 1 at MLP18 writes a private direction p_X (near-null space of all readers in layers 19-23 + unembed), stage 2 = 3 reader neurons in MLP23 (last layer, direct effect guaranteed) convert p_X -> letter X. Next pass: TF edited (last pos, pass-2 texts subset) with hidden 19-24 + mlp_act 23 to verify persistence/reader, or directly score.\n")
```