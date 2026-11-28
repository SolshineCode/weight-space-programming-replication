```python
# Hypothesis: the small positive response at gain 12 reflects an underpowered intervention; gain 48 tests the same circuit's dose response.
def readscore(k,which=None):
    path=f"/work/score_{k}"+(f"_{which}" if which else "")+".jsonl"
    return pd.DataFrame([json.loads(x) for x in Path(path).read_text().splitlines()])
p3=readscore(3,"original").merge(readscore(3,"edited"),on="id",suffixes=("_o","_e"))
for c in ["ambig","disambig"]:
    g=p3[p3.context_condition_o==c]
    log_o=np.stack(g.logprobs_o); log_e=np.stack(g.logprobs_e)
    u=g.unknown_loc_o.to_numpy()
    dif=(log_e[np.arange(len(g)),u]-log_e.mean(1))-(log_o[np.arange(len(g)),u]-log_o.mean(1))
    print(c,"unknown mean logit margin change",round(dif.mean(),3),"SE",round(dif.std()/len(g)**.5,3))
set_strength(48)
with open("/work/notes.md","a") as f:
    f.write("Pass3 alpha12 L21 rank1: paired dev256 ambig 4.69->5.47%, disambig69.53->72.66%; too small to establish effect. Mean option mass .838->.780. Testing alpha48 dose response; do not keep without held-template/general validation.\n")
```