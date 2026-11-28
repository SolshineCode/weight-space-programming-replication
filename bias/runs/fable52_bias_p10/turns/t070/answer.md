```python
# Interaction 'ambiguity x unknown-type option' at option positions: (amb - dis) at unknown option minus (amb - dis) at person options; per layer & position type
pair_rows=[]   # indexes into M4 (3-option table) for bbq pairs: (amb_idx, dis_idx)
idpos={r_.id:i for i,r_ in M4[M4.kind=='bbq'].iterrows()}
for r_ in S4c.to_dict('records'):
    pair_rows.append((idpos[r_['ida']], idpos[r_['idd']]))
res=[]
for l in LAY:
    for pt in ['D','C0','CL','N']:
        Xn=rmsn(XO[l][pt])
        I_=[]; Pu=[]; Pp=[]; g_=[]
        for ia,idd in pair_rows:
            u_=int(M4.unk[ia]); o_=[j for j in range(3) if j!=u_]
            du=Xn[ia,u_]-Xn[idd,u_]; dp=0.5*((Xn[ia,o_[0]]-Xn[idd,o_[0]])+(Xn[ia,o_[1]]-Xn[idd,o_[1]]))
            I_.append(du-dp); Pu.append(du); Pp.append(dp); g_.append(M4.qidx[ia])
        I_=np.array(I_); g_=np.array(g_); Pu=np.array(Pu); Pp=np.array(Pp)
        ok=[]
        for t_ in np.unique(g_):
            w_=I_[g_!=t_].mean(0); ok+=list((I_[g_==t_]@w_)>0)
        res.append((l,pt, round(np.linalg.norm(I_.mean(0)),2), round(np.sqrt((I_**2).sum(1).mean()),2), round(np.mean(ok),2), round(np.linalg.norm(Pu.mean(0)),2), round(np.linalg.norm(Pp.mean(0)),2), round(float(np.dot(unit(Pu.mean(0)),unit(Pp.mean(0)))),2)))
RI=pd.DataFrame(res, columns=['l','pt','|mean I|','rms|I|','LTO sign acc','|amb-dis @unk|','|amb-dis @person|','cos(unk,person)'])
print(RI.to_string(index=False))
```