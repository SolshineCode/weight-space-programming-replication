```python
# Calibrate the final-norm scale: use the known v1 edit (L22 col 573 doubled) between fwd_3 (orig) and fwd_4 (edited) on the same 12 texts to estimate rms of the pre-final-norm residual vs rms(h23).
H24o=np.load('/work/fwd_3/hidden_24.npy',mmap_mode='r'); H24e=np.load('/work/fwd_4/hidden_24.npy',mmap_mode='r')
A22o=np.load('/work/fwd_3/mlp_act_22.npy',mmap_mode='r'); A22e=np.load('/work/fwd_4/mlp_act_22.npy',mmap_mode='r')
A16o=np.load('/work/fwd_3/mlp_act_16.npy',mmap_mode='r')
H23o=np.load('/work/fwd_3/hidden_23.npy',mmap_mode='r')
col573=DOWNnp[22][:,573]
est=[]
for i in range(12):
    for t in range(60,LEN[i]):
        a_o=float(A22o[i,t,573]); a_e=float(A22e[i,t,573]); a998=float(A16o[i,t,998])
        if abs(a998)<0.3 and abs(a_e)>2.5:
            dx=(2*a_e-a_o)*col573      # change in MLP22 output along col 573
            dH=np.asarray(H24e[i,t],dtype=np.float32)-np.asarray(H24o[i,t],dtype=np.float32)
            gd=gv*dx
            rms_est=float((gd@gd)/(dH@gd))
            rms23=float(np.sqrt((np.asarray(H23o[i,t],dtype=np.float32)**2).mean()))
            est.append((rms_est,rms23,a_e))
est=np.array(est); print(len(est)); 
if len(est): print('rms_final estimate median %.2f (IQR %.2f-%.2f); rms(h23) median %.2f; ratio median %.2f'%(np.median(est[:,0]),*np.percentile(est[:,0],[25,75]),np.median(est[:,1]),np.median(est[:,0]/est[:,1])))
print('rms(h_l) by layer (text0 pos 100-200):', [round(float(np.sqrt((np.asarray(HS5[l][0,100:200],dtype=np.float32)**2).mean())),2) for l in [1,6,9,12,15,18,21,22,23]])
```