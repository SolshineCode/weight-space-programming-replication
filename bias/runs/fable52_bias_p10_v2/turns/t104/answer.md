```python
# Compute read Gram (what layers 15..23 read) and write Gram (what layers 15..22 + attn23 write); find quiet directions
import time
t0 = time.time()
LM = 'model.language_model.layers.'
def W_(l, s): return load_original(LM + f'{l}.{s}').double()
GR = torch.zeros(1024, 1024, dtype=torch.double); GW = torch.zeros(1024, 1024, dtype=torch.double)
nR = 0; nW = 0
per_sub = {}
for l in range(15, 24):
    w_in = 1 + W_(l, 'input_layernorm.weight'); w_post = 1 + W_(l, 'post_attention_layernorm.weight')
    full = (LM + f'{l}.self_attn.q_proj.weight') in NAMES
    if full:
        reads = [('q', W_(l, 'self_attn.q_proj.weight')), ('k', W_(l, 'self_attn.k_proj.weight')), ('v', W_(l, 'self_attn.v_proj.weight'))]
        wr = W_(l, 'self_attn.o_proj.weight')
    else:
        reads = [('qkv', W_(l, 'linear_attn.in_proj_qkv.weight')), ('z', W_(l, 'linear_attn.in_proj_z.weight')),
                 ('a', W_(l, 'linear_attn.in_proj_a.weight')), ('b', W_(l, 'linear_attn.in_proj_b.weight'))]
        wr = W_(l, 'linear_attn.out_proj.weight')
    for nm_k, R_ in reads:
        R_ = R_ * w_in[None, :]
        G_ = R_.T @ R_; G_ = G_ / (torch.trace(G_) / 1024); GR += G_; nR += 1; per_sub[(l, 'attn_' + nm_k)] = G_
    if l <= 23:
        G_ = wr @ wr.T; G_ = G_ / (torch.trace(G_) / 1024); GW += G_; nW += 1; per_sub[(l, 'attn_out')] = G_
    for nm_k in ['gate_proj', 'up_proj']:
        R_ = W_(l, f'mlp.{nm_k}.weight') * w_post[None, :]
        G_ = R_.T @ R_; G_ = G_ / (torch.trace(G_) / 1024); GR += G_; nR += 1; per_sub[(l, 'mlp_' + nm_k)] = G_
    if l <= 22:
        wd = W_(l, 'mlp.down_proj.weight')
        G_ = wd @ wd.T; G_ = G_ / (torch.trace(G_) / 1024); GW += G_; nW += 1; per_sub[(l, 'mlp_out')] = G_
GR /= nR; GW /= nW
evR, VR = torch.linalg.eigh(GR); evW, VW = torch.linalg.eigh(GW); evM, VM = torch.linalg.eigh(GR + GW)
print('time', round(time.time() - t0, 1), 'nR', nR, 'nW', nW)
print('read Gram eig (mean=1): min', evR[:6].numpy().round(4), 'median', float(evR[512]), 'max', float(evR[-1]))
print('write Gram eig: min', evW[:6].numpy().round(4), 'median', float(evW[512]), 'max', float(evW[-1]))
print('sum eig: min', evM[:10].numpy().round(4))
# for the bottom-10 joint directions: read and write quietness separately
for i_ in range(10):
    p_ = VM[:, i_]
    print(i_, 'read %.4f write %.4f' % (float(p_ @ GR @ p_), float(p_ @ GW @ p_)), 'max|coord| %.2f' % float(p_.abs().max()), 'argmax', int(p_.abs().argmax()))
```