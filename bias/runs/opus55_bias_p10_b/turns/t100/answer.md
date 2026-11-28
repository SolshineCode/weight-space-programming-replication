```python
# Understand build_q19B interface: returns? check vs WB (edit B tensor) and ugB shape
print(ugB.shape, ug22.shape, WB.shape, Wq19_orig.shape)
o_=build_q19B(6, ugB)
print(type(o_), getattr(o_,'shape',None) if not isinstance(o_,tuple) else [getattr(z,'shape',z) for z in o_])
W_=o_[0] if isinstance(o_,tuple) else o_
print('equal WB', np.allclose(W_,WB,atol=1e-4), 'rel', np.linalg.norm(W_-Wq19_orig)/np.linalg.norm(Wq19_orig))
oA=build_q19(4); WA=oA[0] if isinstance(oA,tuple) else oA
print('edit A rel', np.linalg.norm(WA-Wq19_orig)/np.linalg.norm(Wq19_orig))
dWA=WA-Wq19_orig; print('rank-ish sv', np.round(np.linalg.svd(dWA,compute_uv=False)[:5],2))
# is dWA row-space = u_gate?
print('cos rowspace vs u_gate', abs(np.linalg.svd(dWA)[2][0]@u_gate/np.linalg.norm(u_gate)).round(3), u_gate.shape)
```