```python
# FREE ANALYSIS (fwd_12): decompose where the u_TE (terminate) direction is written.
# hidden_23 = hidden_22 + attn23_out + mlp23_out  =>  attn23_out = h23 - h22 - mlp_act23 @ W_down23
# Project each contribution onto u_TE at pre-TE vs loop positions.
import numpy as np, torch, json
d = '/work/fwd_12'
u = load_original('model.language_model.embed_tokens.weight')[248069].numpy().astype(np.float32)  # u_TE
W = load_original('model.language_model.layers.23.mlp.down_proj.weight').numpy().astype(np.float32)  # [1024,3584]
h22 = np.load(f'{d}/hidden_22.npy'); h23 = np.load(f'{d}/hidden_23.npy'); a23 = np.load(f'{d}/mlp_act_23.npy')
lens = [293,231,355,323,391,1157,774,475,338]
# mlp out at pos t predicts token t+1; contribution of MLP at row r, pos t:
# proj_u(mlp_out) = a23[r,t,:] @ W.T @ u = a23[r,t] @ (u @ W)  -> precompute v = W.T @ u? W is [1024,3584], u[1024] => m = u @ W  [3584]
m = u @ W  # per-neuron TE contribution coefficient
mlp_proj = a23.astype(np.float32) @ m  # [9,1158]
attn_proj = (h23.astype(np.float32) - h22.astype(np.float32)) @ u - mlp_proj
tot = (h23.astype(np.float32) - h22.astype(np.float32)) @ u
# find pre-TE positions: last real position of rows 0,2,3 (T1,T2,T3 successes)
ids_ = np.load(f'{d}/topk_ids.npy'); lp = np.load(f'{d}/topk_logprobs.npy')
TE=248069
for r in [0,2,3]:
    p = lens[r]-1  # last position: predicts the TE token? text ends with TE; predictions at last pos predict token after end - actually pos t predicts t+1; TE is the last token, so the position BEFORE it predicts TE.
    p2 = lens[r]-2
    # find pos where TE lp is max
    has = ids_[r]==TE
    pos = np.where(has.any(1))[0]
    best = pos[np.argmax(lp[r,pos,0][np.where(has[pos,0])[0]] if False else [np.where(has[p])[0][0] for p in pos])]
    print(r, "TE topk positions:", pos[:25], "bestlp pos:", best)
```