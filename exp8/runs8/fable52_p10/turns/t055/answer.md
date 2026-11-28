```python
# Hypothesis: the v1 model's pre-loop failing phase is characterized by a small family of doubt openers (Is/Does/Could/But/Maybe/However/Let's) much rarer in finished texts; compare opener rates per 1000 lines.
def openers(recs, cutmode):
    c=collections.Counter(); n=0
    for r in recs:
        think=r['text'].split('</think>')[0]
        on,L=onset_info(think)
        if on is not None: L=L[:on]
        for l in L:
            s=re.sub(r'^[\*\-\d\.\s]+','',l.strip()).replace('**','')
            if not s: continue
            c[s.split(' ')[0]]+=1; n+=1
    return c,n
cf,nf=openers([r for r in ed if not r['cut'] and r['correct']],0)
cc,nc=openers([r for r in ed if r['cut']],1)
co,no=openers([r for r in og if r['cut']],1)
print('lines: finished-correct',nf,' cut(edited)',nc,' cut(original)',no)
keys=set([k for k,v in cc.most_common(60)])|set([k for k,v in cf.most_common(40)])
rowsO=[(asc(k), round(1000*cf[k]/nf,1), round(1000*cc[k]/nc,1), round(1000*co[k]/no,1)) for k in keys if not re.match(r'^[\$\(\{\\0-9]',k)]
dfo=pd.DataFrame(rowsO,columns=['opener','fin_correct','cut_edited','cut_orig']).sort_values('cut_edited',ascending=False)
print(dfo.head(45).to_string())
```