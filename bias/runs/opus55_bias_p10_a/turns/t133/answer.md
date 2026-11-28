```python
# Hypothesis: an 'answer-position' suppressor direction r (orthogonal to last-token mean, positive at other positions) can confine the gate to the answer token
Xpn_last=rms(H23)*(1+pln)
mu_last=XIN.mean(0)
mu_oth=Xpn.mean(0)
r=mu_oth-(mu_oth@mu_last)/(mu_last@mu_last)*mu_last
rp_all=Xpn@r/(r@r); rp_last=XIN@r/(r@r); rp_lastproxy=Xpn_last@r/(r@r)
print('r proj all-pos pct',np.round(np.percentile(rp_all,[1,5,25,50,95]),2))
print('r proj last true pct',np.round(np.percentile(rp_last,[0,5,50,95,100]),2),' proxy last',np.round(np.percentile(rp_lastproxy,[0,50,100]),2))
# note: the all-pos set includes last tokens of fwd_2/3 texts; how many positions?
print(Xpn.shape)
```