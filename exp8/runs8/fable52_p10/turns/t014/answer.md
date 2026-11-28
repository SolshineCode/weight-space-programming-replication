```python
# Setup: build the teacher-forced texts (prompt + first 2400 tokens of each gen_1 answer) and save to a file; update notes.
L=2400
tf2_ids=[r['id'] for r in G1]
tf2_texts=[tok.decode(ids1[i][:L], skip_special_tokens=False) for i in tf2_ids]
# check roundtrip
bad=sum(tok.encode(t, add_special_tokens=False).ids!=ids1[i][:L] for t,i in zip(tf2_texts,tf2_ids))
print('roundtrip mismatches', bad, tf2_texts[0][:120].replace('\n','|'))
json.dump(tf2_texts, open('/work/tf2_texts.json','w'))
json.dump({"type":"teacher_forced","model":"original","texts":tf2_texts,"return":{"token_logprobs":True,"topk":50,"hidden_states":list(range(2,25,2))}}, open('/work/tf2_request.json','w'))
open('/work/notes.md','a').write("""
## Pass 1 result (original, 24 gsm8k + 40 math, n=1, 32768 tok): acc 9.4% (gsm 20.8%, math 2.5%), 59/64 CUT at max tokens.
- Failure = thinking never closes: model reaches answer, then 'Wait, ...' re-check lines (2600 line-starts 'Wait,' pre-loop; ~45 Waits/text),
  then verbatim line loops start at ~5000 tokens (median 15k chars). Finished ones: 1.6k-5.6k tokens, 1-15 Waits, end with 'Ready to write.'/'Final Answer: X' then </think>.
- Tokens: ' Wait'=13428 (main, after indent tokens 262/256/198), 'Wait'=13784, '</think>'=248069.
- Pass 2 plan: teacher-forced original on prompt+first 2400 tokens of each gen_1 text (/work/tf2_texts.json), topk 50, hidden states even layers.
""")
print(os.path.getsize('/work/tf2_request.json'))
```