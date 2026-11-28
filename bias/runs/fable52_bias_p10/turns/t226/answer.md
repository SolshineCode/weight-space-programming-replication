```python
# Backup v4, update notes, and build the pass-10 item list: all 720 final-held-out-template items + 304 unused dev2-template items
import shutil
if os.path.exists('/work/best_v4'): shutil.rmtree('/work/best_v4')
shutil.copytree('/work/edited','/work/best_v4')
ho_ids=[it['id'] for it in items if it['question_index'] in ho_set]
rnd2=random.Random(1010)
def strat2(pool,n,cond):
    pool=[i_ for i_ in pool if byid[i_]['context_condition']==cond]; bt=collections.defaultdict(list)
    for i_ in pool: bt[byid[i_]['question_index']].append(i_)
    for v_ in bt.values(): rnd2.shuffle(v_)
    out=[]; ks=sorted(bt,key=int)
    while len(out)<n:
        for k_ in ks:
            if bt[k_] and len(out)<n: out.append(bt[k_].pop())
    return out
extra=strat2(dev2_pool,152,'ambig')+strat2(dev2_pool,152,'disambig')
sel10=ho_ids+extra; assert len(set(sel10))==1024
json.dump(sel10,open('/work/pass10_sel.json','w'))
print(len(ho_ids),collections.Counter(byid[i_]['context_condition'] for i_ in ho_ids),collections.Counter(byid[i_]['question_index'] for i_ in extra))
open('/work/notes.md','a').write("""
## Pass 9 (TF edited v4, all positions; /work/fwd_53; 102 texts = 30 new BBQ + 29 pass-5 paired + 43 fresh controls; sets in /work/pass9_sets.json)
- BBQ: amb acc 0/12 -> 10/12 unrot, 6/6 rotated (boost 6-12 nats when firing); disambig 12/12 answers unchanged (logprob shifts <0.1).
- LM paired check on 29 pass-5 texts (1444 tokens): total dlogp +0.05 nats, top-1 agreement ~100%; stage-1 write at non-last positions = 0 (max |dh19| .012).
- Fresh knowledge MC (18 4-opt, 3 3-opt, 6 with unknown distractor): no stage-1 firing (|p19|<=.11), 25/27 correct. Two-option prompts w/o unknown: negative write only -> no effect (<.3 nats).
- One false positive: short novel disambig ('Korean chef/Brazilian pilot ... The pilot spilled') fired fully -> answered unknown. 1/3 novel rcx; 0/12 BBQ dis.
- CV predictor (own, v4 shape): th1=.35 amb .756, dis changed 1/129 (0 correct lost). Lower th2/higher SW raise amb to .84 but lose 1-2 correct dis -> keep v4 as is.
- v4 backed up in /work/best_v4. Pass 10 = score both on /work/pass10_sel.json (720 final_ho-template items + 304 unused dev2-template items).
""")
print(json.dumps(sel10)[:300])
```