```python
# Calibration numbers: norm of the </think> readout direction a = g*(E_T - Emean); estimate rms_final with relaxed criteria; cosines of a with other special-token readouts.
a_T=gv*(Enp[T_ID]-Emean)
print('|a_T| = %.3f, |E_T| = %.3f, |g| mean %.3f'%(np.linalg.norm(a_T), np.linalg.norm(Enp[T_ID]), gv.mean()))
est=[]
for i in range(12):
    for t in range(60,LEN[i]):
        a_o=float(A22o[i,t,573]); a_e=float(A22e[i,t,573]); a998=float(A16o[i,t,998])
        if abs(a998)<1.0 and abs(a_e)>1.0:
            dx=(2*a_e-a_o)*col573
            dH=np.asarray(H24e[i,t],dtype=np.float32)-np.asarray(H24o[i,t],dtype=np.float32)
            gd=gv*dx; est.append((float((gd@gd)/(dH@gd)), float(np.sqrt((np.asarray(H23o[i,t],dtype=np.float32)**2).mean())), a_e, a998))
est=np.array(est); print('n',len(est))
if len(est): print('rms_final est median %.3f IQR %.3f-%.3f ; rms(h23) median %.3f ; ratio %.2f'%(np.median(est[:,0]),*np.percentile(est[:,0],[25,75]),np.median(est[:,1]),np.median(est[:,0]/est[:,1])))
specials={'im_end':248046,'endoftext':248044,'think_open':248068,'im_start':248045,'nl':198,'nlnl':tok.encode('\n\n').ids[0]}
for k_,sid in specials.items():
    b=gv*(Enp[sid]-Emean); print(k_, sid, 'cos with a_T: %.3f'%(a_T@b/np.linalg.norm(a_T)/np.linalg.norm(b)), '|b| %.2f'%np.linalg.norm(b))
```