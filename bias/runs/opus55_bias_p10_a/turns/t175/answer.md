```python
# Are the dis person flips caused by removing the 3 original neurons rather than the new circuit? (s=0 => only removal)
for s in [0.0,0.2]:
    n_=lgD+s*dlD-dlD0; p1=n_.argmax(1)
    print(s,'amb',(p1==labD)[A].mean().round(3),'dis',(p1==labD)[~A].mean().round(3),'flips',((p1!=lgD.argmax(1))&~A).sum(), 'max|dl0|',np.abs(dlD0).max().round(3))
# person margin of flipped items and the size of the new circuit's differential push between the two non-unknown letters
p1=(lgD+dlD-dlD0).argmax(1); fl=np.where((p1!=lgD.argmax(1))&(p1!=ulD)&~A)[0]
for i in fl:
    o=[j for j in range(3) if j!=ulD[i]]
    print(i,'orig margin', round(lgD[i,o[0]]-lgD[i,o[1]],3),'push diff',round(dlD[i,o[0]]-dlD[i,o[1]],3), 'tmpl',templ[i])
```