```python
# Which final-norm formula is consistent with hidden_24? (x/rms(x))*w  vs  (x/rms(x))*(1+w)
r1 = np.sqrt(((Hall[:,24]/nwf)**2).mean(1)); r2 = np.sqrt(((Hall[:,24]/(1+nwf))**2).mean(1))
print('rms(h24/w): mean %.4f sd %.4f | rms(h24/(1+w)): mean %.4f sd %.4f'%(r1.mean(), r1.std(), r2.mean(), r2.std()))
cfg = json.load(open('/model/config.json')); 
print({k_: v_ for k_, v_ in cfg.items() if k_ != 'vision_config'} if 'text_config' not in cfg else cfg['text_config'])
print(os.listdir('/model'))
```