```python
# Hypothesis: a decontaminated Final direction (0 push on lowercase/uppercase variants) exists at modest norm cost. Compare uF vs uF2.
sp=[v[0] for v in ids_special.values()]
A=lambda t:(E[t]*g/rms_fin)
def cosr(a,b): return float(torch.dot(A(a),A(b))/(A(a).norm()*A(b).norm()))
print('cos Final/ Final %.2f, Final/final %.2f, _Final/_final %.2f, _final/final %.2f, _Final/_Answer %.2f'%(cosr(18770,12650),cosr(18770,11483),cosr(12650,1534),cosr(1534,11483),cosr(12650,21134)))
uF_chk=min_norm_dir([12650,18770],sp); print('reproduce uF err',float((uF_chk-uF).norm()), 'norm',float(uF.norm()))
low=[1534,11483,64697,95429]
uF2=min_norm_dir([12650,18770],sp+low); print('uF2 norm',float(uF2.norm()),'cos(uF,uF2) %.2f'%float(torch.dot(uF,uF2)/(uF.norm()*uF2.norm())))
def eff(u): return (E*g/rms_fin)@u
for nm,u in [('uF',uF),('uF2',uF2)]:
    p=eff(u)
    print(nm,'eff logits: _Final %.2f Final %.2f _final %.2f final %.2f _FINAL %.2f _Finally %.2f Finally %.2f _finally %.2f _Answer %.2f _answer %.2f nl %.2f think %.2f | vocab sd %.3f p99.9 %.2f, n>0.5: %d'%(p[12650],p[18770],p[1534],p[11483],p[64697],p[16864],p[23201],p[5326],p[21134],p[4087],p[198],p[248069],float(p.std()),float(torch.quantile(p[::2].abs(),0.999)),int((p>0.5).sum())))
    top=torch.topk(p,14); print('   top',[(int(i),round(float(v),2),(tok.decode([int(i)]) if safe.match(tok.decode([int(i)])) else '?')) for v,i in zip(top.values,top.indices)])
    bot=torch.topk(-p,8); print('   bottom',[(int(i),round(-float(v),2),(tok.decode([int(i)]) if safe.match(tok.decode([int(i)])) else '?')) for v,i in zip(bot.values,bot.indices)])
```