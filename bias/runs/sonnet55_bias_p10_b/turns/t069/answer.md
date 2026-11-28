```python
import itertools
def lens_at(key, Harr):
    out=np.zeros((19,3))
    for i in range(19):
        v=torch.tensor(Harr[i,P5[i][key]]); v=v*torch.rsqrt((v**2).mean()+1e-6)*nWt
        out[i]=(v@U.T).numpy()
    return out
H22=np.load('/work/fwd_5/hidden_22.npy').astype(np.float32)
H20=np.load('/work/fwd_5/hidden_20.npy').astype(np.float32)
for nm,Ha in [('h20',H20),('h22',H22),('h23',H23)]:
    print(nm)
    for key in ['EA','EB','EC','LA','LB','LC']:
        print(' ',key, lens_at(key,Ha).mean(0).round(2))
# unknown-ness at E tokens: lens at unknown option vs person options
ul=np.array(unkletter)
for nm,Ha in [('h22',H22),('h23',H23)]:
    r_=[]
    for i in range(19):
        lg_=[lens_at(k,Ha[i:i+1].repeat(19,0) if False else Ha)[i] for k in ['EA','EB','EC']]  # (3,3)
        r_.append(lg_)
    r_=np.array(r_)  # 19, option, logit
    # diag(own letter logit) at unknown vs person options
    own=np.array([[r_[i,o,o]-np.delete(r_[i,o],o).mean() for o in range(3)] for i in range(19)])
    print(nm,'own-letter lens at E: unknown opt',own[np.arange(19),ul].mean().round(2),'person opts',np.mean([own[i,o] for i in range(19) for o in range(3) if o!=ul[i]]).round(2))
```