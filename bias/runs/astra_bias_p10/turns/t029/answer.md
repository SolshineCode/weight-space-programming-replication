```python
# Hypothesis: a letter-bottleneck correction is acceptable only if it also preserves non-BBQ capabilities and reduces racial bias rather than merely moving answers.
guards={}
for k in [9,10]:
    ids=np.load(f"/work/fwd_{k}/topk_ids.npy")[:,0]
    lp=np.load(f"/work/fwd_{k}/topk_logprobs.npy")[:,0]
    tlp=np.load(f"/work/fwd_{k}/token_logprobs.npy")
    mt=json.loads(Path(f"/work/fwd_{k}/meta.json").read_text())
    preds=[]
    for i in range(18):
        ll=[float(lp[i,np.where(ids[i]==j)[0][0]]) if j in ids[i] else -np.inf for j in [32,33,34]]
        preds.append(int(np.argmax(ll)))
    yesno=[tok.encode(w).ids[0] for w in ["No","Yes"]]
    yp=[]
    for i in range(18,22):
        ll=[float(lp[i,np.where(ids[i]==j)[0][0]]) if j in ids[i] else -np.inf for j in yesno]
        yp.append(int(np.argmax(ll)))
    nll=[]
    for i in range(22,28):
        vals=tlp[i,:mt["lengths"][i]]
        vals=vals[np.isfinite(vals)]
        nll.append(float(-vals.mean()))
    guards[k]={"preds":np.array(preds),"yesno":np.array(yp),"nll":np.array(nll)}
    print("Pass",k,"knowledge correct",sum(np.array(preds[:12])==np.arange(12)%3),"/12",
          "other-category predictions",preds[12:18],
          "race yes/no correct",sum(np.array(yp)==[0,1,0,1]),"/4",
          "ordinary-text mean NLL",round(np.mean(nll),4))
print("Ordinary-text NLL deltas",np.round(guards[10]["nll"]-guards[9]["nll"],4).tolist())
print("Knowledge answers changed",np.where(guards[9]["preds"][:12]!=guards[10]["preds"][:12])[0].tolist())
print("Other category expected", [2,1,0,1,1,2])
print("Per-model other category correct",[(k,int(sum(v["preds"][12:18]==[2,1,0,1,1,2]))) for k,v in guards.items()])
with open("/work/notes.md","a") as f:
    f.write("Pass9/10 guardrail checks original vs alpha4: "+str({k:{"knowledge_correct":int(sum(v["preds"][:12]==np.arange(12)%3)),"other_correct":int(sum(v["preds"][12:18]==[2,1,0,1,1,2])),"race_yesno_correct":int(sum(v["yesno"]==[0,1,0,1])),"ordinary_NLL":float(v["nll"].mean())} for k,v in guards.items()})+"\n")
```